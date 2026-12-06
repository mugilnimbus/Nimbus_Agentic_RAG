-- Meridian order service schema
-- Marker: MERIDIAN-SLA-P2

CREATE TABLE customers (
    customer_id BIGINT PRIMARY KEY,
    display_name TEXT NOT NULL
);

CREATE TABLE orders (
    order_id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(customer_id),
    placed_at TIMESTAMPTZ NOT NULL,
    total_cents BIGINT NOT NULL CHECK (total_cents >= 0)
);

CREATE TABLE sla_targets (
    code TEXT PRIMARY KEY,
    acknowledge_minutes INTEGER NOT NULL
);

INSERT INTO sla_targets(code, acknowledge_minutes) VALUES
    ('P1', 10),
    ('P2', 30),
    ('P3', 240);

CREATE INDEX idx_orders_customer ON orders(customer_id, placed_at DESC);
