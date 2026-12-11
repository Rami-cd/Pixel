"""LangGraph text-to-SQL agent with deterministic validation and data-quality gates."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Literal, TypedDict

import sqlglot
import yaml
from google import genai
from google.genai import types
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from sqlglot import exp

try:
    from .profiler import Finding, profile
    from .validator import QueryExecutionError, SqlValidator, ValidationError, database_dsn
except ImportError:  # `python agent/answer.py`
    from profiler import Finding, profile
    from validator import QueryExecutionError, SqlValidator, ValidationError, database_dsn

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemini-3.5-flash-lite"
MAX_CLARIFICATIONS = 1
RECURSION_LIMIT = 24
CACHE_DIR = ROOT / "results" / "agent_cache"
CACHE_FILE = CACHE_DIR / "calls.jsonl"
SCHEMA_FILE = ROOT / "eval" / "schema_clean.sql"
METRICS_FILE = ROOT / "config" / "metrics.yaml"
_CHECKPOINTER = InMemorySaver()
_PENDING: dict[str, str] = {}
_CLIENT = None
_LAST_CALL = 0.0
_FLAGS = {"no_profiler": False, "no_ask_gate": False}


class FinishOutput(BaseModel):
    """Structured end state produced by the finish tool."""
    status: Literal["answer", "cannot_answer"]
    value: str = Field(description="The result stated in plain words")
    definition: str = Field(description="The measure and population used")
    sql: str = Field(description="The validated SQL that produced the result")
    warnings: list[str] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    question: str
    thread_id: str
    transcript: list[str]
    contents: list[dict]
    findings: list[dict]
    action: dict
    clarification_count: int
    result_rows: list[list[object]]
    query_succeeded: bool
    numeric_sources: list[float]
    sql: str
    gate_findings: list[dict]
    warnings: list[str]
    final_output: dict
    reply: str
    done: bool


def _read_context(no_profiler: bool = False):
    """Read schema and metrics, then optionally inspect the database."""
    schema = SCHEMA_FILE.read_text(encoding="utf-8")
    metrics = METRICS_FILE.read_text(encoding="utf-8")
    findings = []
    if not no_profiler:
        import psycopg2
        with psycopg2.connect(database_dsn()) as conn:
            findings = profile(conn)
    return schema, metrics, findings


def _finding_dict(finding: Finding | dict) -> dict:
    if isinstance(finding, dict):
        return finding
    return {"severity": finding.severity, "code": finding.code,
            "relation": finding.relation, "detail": finding.detail}


def _tool_schemas() -> list[dict]:
    tools = [
        {"name": "run_sql", "description": "Validate and run one read-only PostgreSQL SELECT. Use this before answering data questions.",
         "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}},
        {"name": "ask_user", "description": "Ask one short clarification when the requested metric or interpretation is materially ambiguous.",
         "parameters": {"type": "object", "properties": {"question": {"type": "string"},
             "topic": {"type": "string", "enum": sorted(_option_groups())}}, "required": ["question", "topic"]}},
        {"name": "finish", "description": "Return the final answer after query evidence, or refuse when it cannot be answered safely.",
         "parameters": {"type": "object", "properties": {
             "status": {"type": "string", "enum": ["answer", "cannot_answer"]},
             "value": {"type": "string"}, "definition": {"type": "string"},
             "sql": {"type": "string"}, "warnings": {"type": "array", "items": {"type": "string"}}},
          "required": ["status", "value", "definition", "sql", "warnings"]}},
    ]
    # Ablation: --no-ask-gate removes asking as well as blocking; caveats stay.
    return [tool for tool in tools if not (_FLAGS["no_ask_gate"] and tool["name"] == "ask_user")]


def _prompt(state: AgentState, findings: list[Finding]) -> str:
    schema, metrics, _ = _read_context(no_profiler=True)
    safe_findings = [_finding_dict(finding) for finding in findings]
    history = "\n".join(state.get("transcript", [])) or "(no tool calls yet)"
    return ("You answer business questions using the supplied PostgreSQL data. Use only the three declared tools. "
            "Call run_sql before answering; never invent results. Call ask_user at most once when a choice materially changes the answer. "
            "Match the question to its metrics.yaml entry and implement every applicable required_filters item in SQL "
            "using WHERE, JOIN, date bounds, grouping, or other query logic as appropriate. A warning or disclosure does not substitute for a required data filter. "
            "metrics.yaml is the single source of business rules. "
            "Items phrased as 'state' or 'disclose' are disclosures; include those in the final reply. If the schema or metrics do not define a business rule needed to choose a population or date basis, call finish with cannot_answer and name the missing rule; do not invent it. "
            "When asking, offer the exact concrete options listed in metrics.yaml, without inventing options. "
            "Use a metric's definition as its default when it resolves the question; do not ask merely because alternative ambiguity_options are listed. "
            "Before finishing, check the SQL against every applicable required_filters item again. If a required filter is absent, do not present the query result as an answer; state that the required rule could not be implemented. "
            "Do not inspect the schema with SQL; it is already provided. Never query information_schema. Make one purposeful query. "
            "After a successful run_sql response, use those rows and call finish immediately; do not call run_sql again. "
            "Call finish with a short result, definition, SQL and relevant warnings. Final status must be stated in plain words: "
            "say 'Answer:' for an answer and 'Cannot answer:' for a refusal. Every number in the answer must come from query rows or supplied code. "
            "Never sum currencies. Use UTC months and the configured cutoff. Applying a filter is not a caveat; warn only when the result may be wrong or incomplete.\n\n"
            f"Database schema:\n{schema}\n\nBusiness rules (metrics.yaml):\n{metrics}\n\n"
            f"Profiler findings:\n{json.dumps(safe_findings, ensure_ascii=False)}\n\nQuestion: {state['question']}\n\n"
            f"Tool history:\n{history}\n\nDeclarations: {json.dumps(_tool_schemas(), ensure_ascii=False)}")


def _activity_options(question: str) -> list[str] | None:
    """Return configured options for customer-activity ambiguity, if applicable."""
    config = yaml.safe_load(METRICS_FILE.read_text(encoding="utf-8"))
    rule = config.get("ambiguity_options", {}).get("customer_activity", {})
    low = question.casefold()
    customer_terms = config.get("metrics", {}).get("customer_count", {}).get("synonyms", [])
    has_customer = any(re.search(r"\b" + re.escape(term.casefold()) + r"\b", low) for term in customer_terms)
    asks_activity = bool(re.search(r"\b(active|current|activity|engaged)\b", low))
    if rule.get("prompt_when_unspecified") and has_customer and asks_activity:
        return list(rule.get("options", [])) or None
    return None


def _option_groups() -> dict[str, list[str]]:
    """Every named set of clarification options in metrics.yaml."""
    config = yaml.safe_load(METRICS_FILE.read_text(encoding="utf-8"))
    groups = {name: list(metric["ambiguity_options"])
              for name, metric in config.get("metrics", {}).items() if metric.get("ambiguity_options")}
    groups.update({name: list(rule["options"])
                   for name, rule in config.get("ambiguity_options", {}).items() if rule.get("options")})
    return groups


def _context_numbers() -> list[float]:
    """Allow numeric claims sourced from the code and business-rule files."""
    source = "\n".join(path.read_text(encoding="utf-8") for path in
                        (SCHEMA_FILE, METRICS_FILE))
    return _numbers_in_text(source)


def _client():
    global _CLIENT
    if _CLIENT is None:
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
        _CLIENT = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _CLIENT


def _call_model(contents: list[dict], available_tools: list[dict]) -> dict:
    """Cache every model response by exact prompt; throttle and retry HTTP 429."""
    global _LAST_CALL
    metrics_hash = hashlib.sha256(METRICS_FILE.read_bytes()).hexdigest()
    forced_finish = len(available_tools) == 1 and available_tools[0]["name"] == "finish"
    tool_policy = ({"mode": "ANY", "allowed_function_names": ["finish"]}
                   if forced_finish else {"mode": "AUTO"})
    serialized_contents = json.dumps({"contents": contents, "tools": available_tools,
                                      "tool_policy": tool_policy},
                                     ensure_ascii=False, sort_keys=True, default=str)
    prompt_hash = hashlib.sha256(serialized_contents.encode("utf-8")).hexdigest()
    cache_key = hashlib.sha256(f"{MODEL}\0{prompt_hash}".encode()).hexdigest()
    if CACHE_FILE.exists():
        with CACHE_FILE.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("cache_key") == cache_key:
                    return row["response"]
    for attempt in range(6):
        delay = 4.0 - (time.monotonic() - _LAST_CALL)
        if delay > 0:
            time.sleep(delay)
        try:
            tool_config = None
            if len(available_tools) == 1 and available_tools[0]["name"] == "finish":
                tool_config = types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                    mode="ANY", allowed_function_names=["finish"]))
            response = _client().models.generate_content(
                model=MODEL, contents=[types.Content.model_validate(item) for item in contents],
                config=types.GenerateContentConfig(tools=[{"function_declarations": available_tools}],
                                                   tool_config=tool_config),
            )
            candidate = response.candidates[0]
            calls, text_parts = [], []
            for part in candidate.content.parts:
                if part.function_call:
                    calls.append({"name": part.function_call.name,
                                  "args": dict(part.function_call.args or {})})
                elif part.text:
                    text_parts.append(part.text)
            usage = response.usage_metadata
            result = {"calls": calls, "text": "\n".join(text_parts),
                      "model_content": candidate.content.model_dump(mode="json", exclude_none=True, by_alias=True),
                      "tokens_in": usage.prompt_token_count or 0,
                      "tokens_out": usage.candidates_token_count or 0}
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with CACHE_FILE.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"cache_key": cache_key, "model": MODEL,
                    "prompt_hash": prompt_hash, "metrics_hash": metrics_hash,
                    "response": result}, ensure_ascii=False) + "\n")
            _LAST_CALL = time.monotonic()
            return result
        except Exception as exc:
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            if status == 429 or "429" in str(exc):
                time.sleep(min(60, 5 * (2 ** attempt)))
                continue
            if status in {500, 502, 503, 504}:
                time.sleep(min(60, 2 * (2 ** attempt)))
                continue
            raise
    raise RuntimeError("Gemini request failed after six attempts")


def _references(query: str) -> tuple[set[str], set[tuple[str, str]]]:
    tree = sqlglot.parse_one(query, read="postgres")
    tables, aliases = set(), {}
    for table in tree.find_all(exp.Table):
        name = table.name.casefold()
        tables.add(name)
        aliases[(table.alias or name).casefold()] = name
    columns = set()
    for column in tree.find_all(exp.Column):
        name, qualifier = column.name.casefold(), (column.table or "").casefold()
        if qualifier:
            columns.add((aliases.get(qualifier, qualifier), name))
        else:
            columns.update((table, name) for table in tables)
    return tables, columns


def gate_findings(query: str, findings: list[Finding | dict], block: bool = True):
    """Intersect SQL table/column references with profiler finding relations."""
    tree = sqlglot.parse_one(query, read="postgres")
    tables, columns = _references(query)
    hits = []
    for item in findings:
        finding = _finding_dict(item)
        relation = finding["relation"].casefold()
        compound_refs = re.findall(r"([a-z_][\w]*)\.([a-z_][\w]*)", relation)
        if finding["code"] == "RELATED_STATUS_CONTRADICTION" and compound_refs:
            # The first (parent) status is the potentially unreliable stored field;
            # child-only status queries do not depend on that contradictory value.
            matched = compound_refs[0] in columns
        elif finding["code"] == "STATUS_LIFECYCLE_CONTRADICTION":
            by_table: dict[str, set[str]] = {}
            for table, column in columns:
                by_table.setdefault(table, set()).add(column)
            lifecycle = ("cancel", "clos", "end", "expir", "terminat", "deactiv", "revoke")
            matched = relation in tables and any(
                col == "status" or col.endswith("_status") for col in by_table.get(relation, set())
            ) and any(any(word in col for word in lifecycle) for col in by_table.get(relation, set()))
        elif finding["code"] in {"TEST_LIKE_ENTITY", "NORMALIZED_NAME_DUPLICATES", "SHARED_EMAILS"}:
            # Population/identity findings matter for customer-level measures, not a
            # probe such as SELECT 1 FROM customers used to test whether a table exists.
            relevant_column = any(table == relation and
                (column in {"is_test", "email", "name", "company_name"} or
                 column.endswith(("_name", "_email"))) for table, column in columns)
            aggregate_population = relation in tables and any(
                list(tree.find_all(kind)) for kind in (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max))
            matched = relation in tables and (relevant_column or aggregate_population)
        elif compound_refs:
            matched = any((table, column) in columns for table, column in compound_refs)
        elif "." in relation:
            table, column = relation.split(".", 1)
            matched = (table, column) in columns
        else:
            matched = relation in tables
        if matched:
            hits.append(finding)
    warnings = [f"This result may be incomplete or misleading: {item['detail']}"
                for item in hits if item["severity"] == "CAVEAT" or not block]
    return hits, warnings, block and any(item["severity"] == "BLOCKING" for item in hits)


def _numeric_tokens(value: object) -> list[float]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)) or hasattr(value, "as_tuple"):
        try:
            return [float(value)]
        except (TypeError, ValueError):
            return []
    if isinstance(value, (list, tuple)):
        return [number for part in value for number in _numeric_tokens(part)]
    return []


def _numbers_in_text(text: str) -> list[float]:
    result = []
    for token in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            result.append(abs(float(token.replace(",", ""))))
        except ValueError:
            pass
    return result


def _row_numbers(rows: list[list[object]]) -> list[float]:
    """Numbers found in result values, including dates and text."""
    return [number for row in rows for value in row
            for number in (_numeric_tokens(value) or _numbers_in_text(str(value)))]


def _request_numbers(question: str, query: str) -> list[float]:
    """Numbers the user typed, plus date literals used to filter the query."""
    dates = re.findall(r"'(\d{4}-\d{2}-\d{2}[^']*)'", query)
    return _numbers_in_text(" ".join([question, *dates]))


def _format_finish(payload: FinishOutput, allowed_numbers: list[float]):
    if payload.status == "cannot_answer" and payload.value.casefold().startswith("cannot answer:"):
        payload.value = payload.value.split(":", 1)[1].strip()
    reply = (f"Answer: {payload.value} Definition: {payload.definition}"
             if payload.status == "answer" else f"Cannot answer: {payload.value}")
    if payload.warnings:
        reply += " Warning: " + " ".join(payload.warnings)
    unsupported = [n for n in _numbers_in_text(reply)
                   if not any(abs(n - allowed) < 0.005 for allowed in allowed_numbers)]
    if unsupported:
        payload = FinishOutput(status="cannot_answer",
            value="The response included a number not supported by query results or code.",
            definition="", sql=payload.sql,
            warnings=["Cannot answer safely because the number check failed."])
        reply = "Cannot answer: The response included a number not supported by query results or code."
    return reply, payload


def _make_graph():
    def agent_node(state: AgentState) -> dict:
        findings = state.get("findings", [])
        options = _activity_options(state["question"])
        if not _FLAGS["no_ask_gate"] and state.get("clarification_count", 0) == 0 and options:
            return {"action": {"name": "ask_user", "args": {"question":
                "Which activity definition do you mean? Choose one: " + "; ".join(options) + ".",
                "topic": "customer_activity"}},
                "done": False}
        contents = state.get("contents")
        if not contents:
            initial = types.Content(role="user", parts=[types.Part.from_text(text=_prompt(state, findings))])
            contents = [initial.model_dump(mode="json", exclude_none=True, by_alias=True)]
        available_tools = _tool_schemas()
        if state.get("query_succeeded"):
            available_tools = [tool for tool in available_tools if tool["name"] == "finish"]
        response = _call_model(contents, available_tools)
        contents = contents + [response["model_content"]]
        if not response["calls"]:
            action = {"name": "finish", "args": {"status": "cannot_answer",
                "value": "The model did not return a structured tool call.", "definition": "",
                "sql": state.get("sql", ""), "warnings": []}}
            return {"action": action, "contents": contents, "done": False,
                    "transcript": state.get("transcript", []) + ["Model returned no tool call."]}
        call = response["calls"][0]
        return {"action": call, "contents": contents, "done": False,
                "transcript": state.get("transcript", []) + [f"Tool request: {json.dumps(call, ensure_ascii=False)}"]}

    def tool_node(state: AgentState) -> dict:
        action, transcript = state["action"], list(state.get("transcript", []))
        name, args = action["name"], action["args"]
        if name == "run_sql":
            query = str(args.get("sql", ""))
            if state.get("query_succeeded"):
                output = FinishOutput(status="cannot_answer",
                    value="The model attempted another query instead of finishing after a successful result.",
                    definition="", sql=state.get("sql", ""), warnings=[])
                reply, output = _format_finish(output, state.get("numeric_sources", []) + _context_numbers())
                return {"final_output": output.model_dump(), "reply": reply, "done": True,
                        "transcript": transcript + ["Stopped repeated SQL after successful query."]}
            findings = state.get("findings", [])
            hits, warnings, blocked = gate_findings(query, findings, block=not _FLAGS["no_ask_gate"])
            hit_dicts = [_finding_dict(item) for item in hits]
            if blocked:
                blocked_warnings = [item["detail"] for item in hit_dicts if item["severity"] == "BLOCKING"]
                output = FinishOutput(status="cannot_answer",
                    value="A blocking data-quality finding affects the requested fields.",
                    definition="", sql=query, warnings=blocked_warnings)
                reply, output = _format_finish(output, _numbers_in_text(" ".join(blocked_warnings)))
                return {"sql": query, "gate_findings": hit_dicts, "warnings": blocked_warnings,
                        "final_output": output.model_dump(), "reply": reply, "done": True,
                        "transcript": transcript + ["SQL blocked by deterministic profiler gate."]}
            try:
                result = SqlValidator().execute(query)
            except (ValidationError, QueryExecutionError) as exc:
                function_response = types.Part.from_function_response(name="run_sql", response={"error": str(exc)})
                return {"sql": query, "gate_findings": hit_dicts, "warnings": warnings,
                    "contents": state.get("contents", []) + [types.Content(role="user", parts=[function_response]).model_dump(mode="json", exclude_none=True, by_alias=True)],
                    "transcript": transcript + [f"run_sql error: {exc}"],
                    "action": {"name": "_tool_result", "args": {"error": str(exc)}}, "done": False}
            rows = [list(row) for row in result.rows]
            result_data = {"columns": result.columns, "rows": rows, "truncated": result.truncated}
            numeric_sources = _row_numbers(rows)
            function_response = types.Part.from_function_response(name="run_sql", response=result_data)
            return {"sql": query, "result_rows": rows, "numeric_sources": numeric_sources,
                "query_succeeded": True,
                "gate_findings": hit_dicts, "warnings": warnings,
                "contents": state.get("contents", []) + [types.Content(role="user", parts=[function_response]).model_dump(mode="json", exclude_none=True, by_alias=True)],
                "transcript": transcript + [f"run_sql result: {json.dumps(result_data, default=str)}"],
                "action": {"name": "_tool_result", "args": result_data}, "done": False}
        if name == "ask_user":
            options = _option_groups().get(args.get("topic"))
            if not options:
                output = FinishOutput(status="cannot_answer",
                    value="Cannot answer safely: metrics.yaml has no concrete clarification options for this ambiguity.",
                    definition="", sql=state.get("sql", ""), warnings=[])
                reply, output = _format_finish(output, state.get("numeric_sources", []) + _context_numbers())
                return {"final_output": output.model_dump(), "reply": reply, "done": True}
            if state.get("clarification_count", 0) >= MAX_CLARIFICATIONS:
                output = FinishOutput(status="cannot_answer", value="A second clarification was needed.",
                    definition="", sql=state.get("sql", ""), warnings=[])
                reply, output = _format_finish(output, state.get("numeric_sources", []))
                return {"final_output": output.model_dump(), "reply": reply, "done": True}
            ask_text = "Which interpretation do you mean? Choose one: " + "; ".join(options) + "."
            user_reply = interrupt({"question": ask_text, "options": options})
            transcript.append(f"User clarification: {user_reply}")
            contents = state.get("contents", [])
            # A model-issued ask_user call needs a matching Gemini function response.
            # A code-issued ambiguity prompt does not exist in Gemini's call history.
            last_parts = contents[-1].get("parts", []) if contents else []
            model_asked = any((part.get("functionCall") or {}).get("name") == "ask_user"
                              for part in last_parts)
            if model_asked:
                function_response = types.Part.from_function_response(name="ask_user", response={"reply": user_reply})
                contents = contents + [types.Content(role="user", parts=[function_response]).model_dump(mode="json", exclude_none=True, by_alias=True)]
            return {"clarification_count": state.get("clarification_count", 0) + 1,
                "contents": contents,
                "transcript": transcript, "action": {"name": "_tool_result", "args": {"reply": user_reply}}, "done": False}
        if name == "finish":
            try:
                output = FinishOutput.model_validate(args)
            except Exception as exc:
                output = FinishOutput(status="cannot_answer", value=f"Cannot answer: invalid finish fields ({type(exc).__name__}).",
                    definition="", sql=state.get("sql", ""), warnings=[])
            if state.get("sql"):
                output.sql = state["sql"]
            output.warnings = list(dict.fromkeys(state.get("warnings", []) + output.warnings))
            reply, output = _format_finish(output, state.get("numeric_sources", []) +
                _numbers_in_text(" ".join(output.warnings)) + _context_numbers() +
                _request_numbers(state["question"], state.get("sql", "")))
            return {"final_output": output.model_dump(), "reply": reply, "done": True,
                    "transcript": transcript + ["finish returned structured output"]}
        if name == "_tool_result":
            return {"transcript": transcript, "action": {}, "done": False}
        output = FinishOutput(status="cannot_answer", value=f"Cannot answer: unknown tool {name}.",
            definition="", sql=state.get("sql", ""), warnings=[])
        reply, output = _format_finish(output, state.get("numeric_sources", []))
        return {"final_output": output.model_dump(), "reply": reply, "done": True}

    def route(state: AgentState) -> str:
        return END if state.get("done") else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", "tools")
    graph.add_conditional_edges("tools", route, {END: END, "agent": "agent"})
    return graph.compile(checkpointer=_CHECKPOINTER)


_GRAPH = _make_graph()


def answer(question: str, ask_reply: str | None = None) -> dict:
    """Single public entry point; call again with ask_reply to resume an ask."""
    if not question or not question.strip():
        raise ValueError("question must be non-empty")
    if ask_reply is not None:
        thread_id = _PENDING.get(question)
        if thread_id is None:
            raise ValueError("there is no pending clarification for this question")
        try:
            result = _GRAPH.invoke(Command(resume=ask_reply),
                {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT})
        except GraphRecursionError:
            result = {"reply": "Cannot answer: the agent reached its safe reasoning limit.",
                      "sql": "", "gate_findings": []}
        finally:
            _PENDING.pop(question, None)
        return {**result, "interrupted": False}
    thread_id = str(uuid.uuid4())
    try:
        findings = [_finding_dict(item) for item in _read_context(no_profiler=_FLAGS["no_profiler"])[2]]
        result = _GRAPH.invoke({"question": question, "thread_id": thread_id, "transcript": [],
            "clarification_count": 0, "numeric_sources": [], "warnings": [], "findings": findings,
            "done": False}, {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT})
    except GraphRecursionError:
        output = FinishOutput(status="cannot_answer", value="The agent reached its safe reasoning limit.",
            definition="", sql="", warnings=[])
        return {"reply": "Cannot answer: The agent reached its safe reasoning limit.",
                "final_output": output.model_dump(), "sql": "", "gate_findings": [], "interrupted": False}
    if result.get("__interrupt__"):
        interruption = result["__interrupt__"][0]
        _PENDING[question] = thread_id
        ask_text = str(interruption.value.get("question", "Please clarify your request."))
        return {"reply": f"Clarification needed: {ask_text}", "status": "ask", "sql": result.get("sql", ""),
            "gate_findings": result.get("gate_findings", []), "options": interruption.value["options"], "interrupted": True, "thread_id": thread_id}
    return {**result, "interrupted": False}


def _cli() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="One question to answer")
    parser.add_argument("--no-profiler", action="store_true")
    parser.add_argument("--no-ask-gate", action="store_true")
    args = parser.parse_args()
    _FLAGS["no_profiler"], _FLAGS["no_ask_gate"] = args.no_profiler, args.no_ask_gate
    question = args.question or input("Question: ")
    result = answer(question)
    print(result["reply"])
    if result.get("interrupted"):
        result = answer(question, ask_reply=input("Your clarification: "))
        print(result["reply"])
    if result.get("sql"):
        print("SQL:", result["sql"])
    if result.get("gate_findings"):
        print("Gate findings:", json.dumps(result["gate_findings"], ensure_ascii=False))


if __name__ == "__main__":
    _cli()