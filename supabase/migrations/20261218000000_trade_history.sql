-- Full trade history for the paper-trading bot.
-- NOT applied automatically. Review, then run it once in the Supabase
-- dashboard (SQL Editor) or with `supabase db push`.
-- Safe to run twice: every statement checks whether the object exists.

-- Every filled Alpaca order (buys, bot sells, take-profit and stop-loss legs).
create table if not exists public.trade_fills (
    order_id    text primary key,          -- Alpaca order id
    symbol      text not null,
    side        text not null check (side in ('buy', 'sell')),
    qty         numeric not null check (qty > 0),
    price       numeric not null check (price > 0),   -- average fill price
    filled_at   timestamptz not null,
    order_type  text,                      -- market / limit (take-profit) / stop (stop-loss)
    order_class text,                      -- simple / bracket / ...
    status      text,
    synced_at   timestamptz not null default now()
);
create index if not exists trade_fills_symbol_filled_at on public.trade_fills (symbol, filled_at);

-- Every decision the bot made, also when it placed no order
-- (the same columns as trade_log.csv).
create table if not exists public.trade_decisions (
    id                        bigint generated always as identity primary key,
    decided_at                timestamptz not null default now(),
    symbol                    text not null,
    price                     numeric,
    ml_up_probability         numeric,
    action                    text not null,
    risk_level                text,
    execution_status          text,
    reason                    text,
    ml_walk_forward_accuracy  numeric,
    ml_baseline_accuracy      numeric,
    ml_beats_baseline         boolean
);
create index if not exists trade_decisions_decided_at on public.trade_decisions (decided_at desc);

-- Account value once per day (the second run of a day overwrites the first).
create table if not exists public.equity_snapshots (
    snapshot_date date primary key,
    equity        numeric not null,
    cash          numeric,
    last_equity   numeric,
    recorded_at   timestamptz not null default now()
);

-- Row-level security. The bot and the dashboard both use SUPABASE_KEY,
-- so that key's role must be able to read and add rows. Nobody can delete.
-- If SUPABASE_KEY is the anon key, anyone who has it could also add rows;
-- to prevent that, give GitHub Actions the service_role key instead (it
-- bypasses these policies) and drop the insert/update policies below.
alter table public.trade_fills      enable row level security;
alter table public.trade_decisions  enable row level security;
alter table public.equity_snapshots enable row level security;

do $$
declare t text;
begin
    foreach t in array array['trade_fills', 'trade_decisions', 'equity_snapshots'] loop
        if not exists (select 1 from pg_policies where schemaname = 'public' and tablename = t and policyname = t || '_read') then
            execute format('create policy %I on public.%I for select to anon, authenticated using (true)', t || '_read', t);
        end if;
        if not exists (select 1 from pg_policies where schemaname = 'public' and tablename = t and policyname = t || '_insert') then
            execute format('create policy %I on public.%I for insert to anon, authenticated with check (true)', t || '_insert', t);
        end if;
    end loop;
    -- Upserts (re-syncing a fill, the day's second equity snapshot) also need update.
    foreach t in array array['trade_fills', 'equity_snapshots'] loop
        if not exists (select 1 from pg_policies where schemaname = 'public' and tablename = t and policyname = t || '_update') then
            execute format('create policy %I on public.%I for update to anon, authenticated using (true) with check (true)', t || '_update', t);
        end if;
    end loop;
end $$;
