# Ask Your Data

**An analytics agent that knows when not to trust its own answer.**

Text-to-SQL tools return a clean-looking number even when the data behind it is broken. This agent checks the data first, then **answers**, **warns**, **asks** or **refuses**.

## Results

**Confidently wrong answers dropped from 16/30 to 0/30**, with the same number of correct answers.

| 30 development questions | Text-to-SQL + retry | This agent |
|---|---:|---:|
| Confidently wrong (wrong, with no warning) | 16/30 | **0/30** |
| Asked on ambiguous questions | 0/7 | **5/7** |
| Refused unanswerable questions | 1/3 | **3/3** |
| Correct | 12/30 | 12/30 |
| Wrong, but flagged with a warning | 1/30 | 13/30 |
| Clear questions warned, asked or refused | 0/8 | 4/8 |

The 95% intervals for confidently wrong answers do not overlap (36–70% vs. 0–11%). The gain is in safety rather than accuracy, and it costs some extra caution on clear questions.

Both systems use `gemini-3.5-flash-lite` and the same business rules.

## How it works

1. **Data profiler:** plain code that finds test accounts, duplicates, orphan rows, inconsistent categories, mixed currencies, status contradictions and incomplete periods.
2. **LangGraph agent:** works from the schema, business definitions and profiler findings, with three tools: `run_sql`, `ask_user` and `finish`.
3. **SQL validator:** one `SELECT` only, approved tables and functions, read-only role, timeout and row limit.
4. **Code gate:** turns data problems touched by a query into warnings or refusals, without relying on the model to notice.
5. **Number check:** blocks answers containing numbers it cannot trace to a source.

## How it was measured

- A seeded synthetic SaaS database with deliberately planted data defects.
- 30 questions: 8 clear, 7 ambiguous, 3 unanswerable, 12 traps.
- Gold answers computed by code and cross-checked against a hidden manifest.
- A deterministic grader (no LLM judge), frozen before the agent was built.

**Scope:** these are development-set results from one run on synthetic data, and the agent was debugged against these questions. Testing on unseen questions is the next step.

## Run it

This repository holds the agent. It expects a Postgres database matching `eval/schema_clean.sql`; the data generator and evaluation files are not included.

Needs Python 3.11 and a Gemini API key. Add to `.env`:

```
GEMINI_API_KEY=<your key>
AGENT_RO_URL=<read-only Postgres connection URL>
```

Then:

```bash
pip install -r requirements.txt
python -m agent.answer "How many plans do we offer?"
```

## Next steps

- Fix flagged problems instead of only warning, after confirming with the user.
- Reduce unnecessary warnings on clear questions.
- Evaluate on held-out questions and a real dataset (Olist).
- Measure how error rates change as data quality gets worse.