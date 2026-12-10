# Vera Merchant AI Engine v2 — magicpin AI Challenge

A lean, fault-tolerant WhatsApp message engine implementing all 5 required Vera endpoints (`GET /v1/healthz`, `GET /v1/metadata`, `POST /v1/context`, `POST /v1/tick`, `POST /v1/reply`), plus `POST /v1/teardown` and standalone `compose(category, merchant, trigger, customer?)`.

## Architecture (Code Decides -> LLM Writes -> Code Verifies)

1. **Version-Diffing Store + SQLite WAL (`vera_bot/store.py`)**
   - O(1) in-memory maps backed by lightweight SQLite WAL (`vera_state.db`) so state survives host restarts and cleans up cleanly on `/v1/teardown`.
   - Atomic version checks (`200` on new/higher version, `409 stale_version` on duplicate/older, `400 invalid_scope` on bad scope).
   - Diffs old vs. new payloads on version bumps to explicitly flag newly injected Phase 3 digest items and metric shifts as `fresh_deltas`.
   - SHA-256 LRU cache keyed by context versions guarantees 100% determinism and `<1ms` repeat lookups.

2. **3-Tier Failover LLM Router (`vera_bot/llm_client.py`)**
   - **Primary**: Gemini `gemini-2.5-flash` (`temperature=0.0`).
   - **Automatic Backup**: Groq `llama-3.3-70b-versatile` (`temperature=0.0`) via per-provider circuit breaker (opens for 60s after 3 consecutive errors/429s).
   - **Final Safety Net**: Built-in deterministic Python engine if both APIs fail or `/v1/tick` hits its 18-second hard deadline.

3. **Grounded Composer + Post-LLM Verifier (`vera_bot/composer.py`)**
   - Pre-computes exact peer gaps and milestone deltas, names sources for numbers, and records a `promised_artifact` slug per message.
   - Post-LLM gate strips URLs (`-3` penalty prevention), blocks `vocab_taboo`, rejects hallucinated numbers not present in the 4 contexts (`-2` prevention), and enforces a single CTA.

4. **Promised-Artifact FSM Reply Engine (`vera_bot/reply_engine.py`)**
   - Delivers the exact artifact promised in Turn 1 (compliance checklist, research abstract + patient note, recall pickup workflow, review replies, IPL delivery copy) when a merchant commits (`"ok lets do it"`, `"yes"`), with zero follow-up qualifying questions.
   - Detects WhatsApp Business auto-replies across turns and conversation IDs (`wait 4h -> wait 24h -> end`), exits immediately on hostile/opt-out (`end` + merchant suppression), and redirects off-topic curveballs (e.g., GST).

## Local Run & Judge Simulator

```bash
pip install -r requirements.txt
cp .env.example .env
# Paste your GEMINI_API_KEY and GROQ_API_KEY into .env (never commit .env!)
uvicorn bot:app --host 0.0.0.0 --port 8080
```

Then run `judge_simulator.py` from the challenge package against `http://localhost:8080`.

## Deploy to a Public URL (Render / Railway)

1. Push this folder to GitHub (`.gitignore` excludes `.env` and `vera_state.db`).
2. Create a Web Service on Render (auto-reads `render.yaml`) or Railway (`Dockerfile` / `Procfile`).
3. Add `GEMINI_API_KEY`, `GROQ_API_KEY`, `TEAM_NAME`, `TEAM_MEMBERS`, and `CONTACT_EMAIL` in the hosting dashboard.
4. Keep it on a single non-sleeping instance (`--workers 1`), verify `https://<your-url>/v1/healthz`, and submit `https://<your-url>` (without `/v1`).

*Production scaling note*: Beyond the challenge's 10 req/s single-node test window, scaling to 10,000+ concurrent merchants swaps SQLite for Redis Cluster + PostgreSQL and decouples `/v1/tick` LLM execution onto an autoscaled worker queue with distributed per-conversation locks.
