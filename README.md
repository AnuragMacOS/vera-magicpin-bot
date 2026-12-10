# Vera

> A deterministic 4-context WhatsApp messaging engine built with FastAPI, Groq (`openai/gpt-oss-120b`), Gemini (`gemini-2.5-flash`) failover, and SQLite WAL for the magicpin AI Challenge.

[https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white]
[https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white]
[https://img.shields.io/badge/LLM-Groq%20%2B%20Gemini-F55036?style=flat-square]
[https://img.shields.io/badge/Storage-SQLite%20WAL-003B57?style=flat-square&logo=sqlite&logoColor=white]
[https://img.shields.io/badge/Deploy-Render-46E3B7?style=flat-square&logo=render&logoColor=black]

## Live Endpoint

> **Base URL:** `https://vera-magicpin-bot-h7ba.onrender.com`  
> **Health Check:** `GET /v1/healthz` · **Metadata:** `GET /v1/metadata`

## What It Does

Vera takes four live context layers—**Category**, **Merchant**, **Trigger**, and optional **Customer**—and decides what to send, when to send it, and how to handle replies without fabricating data.

- **Versioned Context Store (`vera_bot/store.py`)**: Stores all four scopes in memory with SQLite WAL persistence for crash recovery, rejects stale/duplicate versions (`409`), and diffs incoming updates so mid-run context changes get surfaced immediately.
- **Trigger Ranking & Budgeting (`bot.py`)**: Filters suppressed recipients, opt-outs, and expired triggers, ranks the rest with a priority heap (urgency, fresh context diffs, expiry window), caps ticks at 20 actions, and isolates per-trigger failures.
- **Grounded Composition (`vera_bot/composer.py`)**: Runs at `temperature=0.0` with a post-generation verifier that strips URLs, blocks category taboo terms, catches ungrounded numbers, and falls back to deterministic templates if an LLM call times out or fails validation.
- **Multi-Provider Failover (`vera_bot/llm_client.py`)**: Zero-SDK `httpx` client routing Groq primary to Gemini backup (supports both AI Studio and Vertex Express keys) with per-provider circuit breaking and `Retry-After` handling on `429`.
- **Stateful Reply Engine (`vera_bot/reply_engine.py`)**: Handles merchant and customer replies separately—detects auto-reply loops (`wait 4h -> wait 24h -> end`), hostile opt-outs (`end` + suppress), deferrals/refusals before agreement, off-topic questions, and delivers the Turn-1 promised artifact on commitment.

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/v1/healthz` | Uptime and loaded context counts |
| `GET` | `/v1/metadata` | Team info, active model chain, version |
| `POST` | `/v1/context` | Idempotent upsert (`200` accepted, `409` stale, `400` invalid scope) |
| `POST` | `/v1/tick` | Rank available triggers and return up to 20 WhatsApp actions |
| `POST` | `/v1/reply` | Stateful multi-turn reply handler (`send`, `wait`, or `end`) |
| `POST` | `/v1/teardown` | Reset in-memory and SQLite state between test runs |

## Project Structure

```text
.
├── bot.py                 # FastAPI server, /v1/tick scheduler, standalone compose()
├── vera_bot/
│   ├── store.py           # Thread-safe state store, version diffing, LRU cache, SQLite WAL
│   ├── llm_client.py      # Groq -> Gemini httpx router + circuit breaker
│   ├── composer.py        # Fact extraction, prompt builder, grounding verifier, templates
│   └── reply_engine.py    # Per-conversation FSM for merchant and customer replies
├── test_local.py          # End-to-end local protocol & state tests
├── requirements.txt
├── Dockerfile
└── render.yaml
```

## Local Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Add GROQ_API_KEY and GEMINI_API_KEY in .env
uvicorn bot:app --host 0.0.0.0 --port 8080
```

On macOS with Python 3.12+, prefix with certifi if SSL verification fails:

```bash
SSL_CERT_FILE=$(python3 -m certifi) python3 -m uvicorn bot:app --host 0.0.0.0 --port 8080
```

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | — | Primary LLM key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Primary Groq model |
| `GEMINI_API_KEY` | — | Backup LLM key (`AIza...` or `AQ...`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Backup Gemini model |
| `LLM_CONCURRENCY` | `2` | Max concurrent LLM calls per tick |
| `TICK_DEADLINE_SECONDS` | `18` | Hard deadline before falling back to templates |
| `CONTACT_EMAIL` | — | Returned in `GET /v1/metadata` |

## Deployment

Configured for [Render](https://render.com) via `Dockerfile` / `render.yaml`:

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn bot:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/v1/healthz`
