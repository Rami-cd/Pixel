ALTER DATABASE company SET timezone TO 'UTC';
CREATE TABLE plans (
    plan_id       INTEGER       PRIMARY KEY,
    plan_name     TEXT          NOT NULL,   
    monthly_price NUMERIC(10,2) NOT NULL,   
    currency      TEXT          NOT NULL    
);
CREATE TABLE customers (
    customer_id  INTEGER PRIMARY KEY,
    company_name TEXT    NOT NULL,          
    email        TEXT,                      
    country      TEXT,                      
    region       TEXT,                      
    signup_date  DATE    NOT NULL,          
    is_test      BOOLEAN NOT NULL DEFAULT FALSE,  
    status       TEXT,                      
    currency     TEXT                       
);
CREATE TABLE subscriptions (
    subscription_id INTEGER     PRIMARY KEY,
    customer_id     INTEGER     NOT NULL,   
    plan_id         INTEGER     NOT NULL,
    start_date      DATE        NOT NULL,   
    end_date        DATE,                   
    status          TEXT        NOT NULL,   
    cancelled_at    TIMESTAMPTZ             
);
CREATE TABLE invoices (
    invoice_id      INTEGER       PRIMARY KEY,
    customer_id     INTEGER       NOT NULL,   
    subscription_id INTEGER,                  
    invoice_date    TIMESTAMPTZ   NOT NULL,   
    amount          NUMERIC(12,2) NOT NULL,   
    currency        TEXT          NOT NULL,   
    status          TEXT          NOT NULL    
);
CREATE TABLE refunds (
    refund_id   INTEGER       PRIMARY KEY,
    invoice_id  INTEGER       NOT NULL,       
    refund_date DATE          NOT NULL,       
    amount      NUMERIC(12,2) NOT NULL,       
    reason      TEXT                          
);
CREATE TABLE usage_events (
    event_id        BIGINT      PRIMARY KEY,
    customer_id     INTEGER     NOT NULL,     
    event_type      TEXT        NOT NULL,     
    event_timestamp TIMESTAMPTZ NOT NULL      
);
CREATE INDEX idx_subscriptions_customer ON subscriptions (customer_id);
CREATE INDEX idx_invoices_customer      ON invoices (customer_id);
CREATE INDEX idx_invoices_date          ON invoices (invoice_date);
CREATE INDEX idx_refunds_invoice        ON refunds (invoice_id);
CREATE INDEX idx_usage_customer         ON usage_events (customer_id);
CREATE INDEX idx_usage_timestamp        ON usage_events (event_timestamp);