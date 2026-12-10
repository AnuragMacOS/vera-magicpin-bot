# Vera

> A FastAPI messaging engine built for the magicpin AI Challenge. Takes category, merchant, trigger, and customer context to generate WhatsApp messages and handle replies with Groq + Gemini failover.

[https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white]
[https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white]
[https://img.shields.io/badge/LLM-Groq%20%2B%20Gemini-F55036?style=flat-square]
[https://img.shields.io/badge/Database-SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white]
[https://img.shields.io/badge/Deploy-Render-46E3B7?style=flat-square&logo=render&logoColor=black]

## Live API

> **URL:** `https://vera-magicpin-bot-h7ba.onrender.com`  
> **Health:** `/v1/healthz` · **Metadata:** `/v1/metadata`

## Features

- **4-Context Message Composer** — Uses category voice, merchant metrics/offers, trigger data, and optional customer history to write grounded WhatsApp messages (`temperature=0`).
- **Groq → Gemini Failover** — Runs `openai/gpt-oss-120b` on Groq as primary, falls back to `gemini-2.5-flash` on errors or rate limits, and uses deterministic templates as a safety net.
- **Reply Handling** — Detects auto-replies (`wait 4h -> 24h -> end`), hostile opt-outs, off-topic questions, and commitment replies.
- **Persistence & Caching** — SQLite WAL state recovery across restarts plus versioned context diffing and LRU response caching.

## Endpoints

- `GET /v1/healthz` — server status and loaded context counts
- `GET /v1/metadata` — team details and active model chain
- `POST /v1/context` — ingest or update context (`200` ok, `409` stale version)
- `POST /v1/tick` — rank triggers and return outbound actions
- `POST /v1/reply` — handle incoming replies (`send`, `wait`, `end`)

## Run Locally

```bash
git clone [https://github.com/AnuragMacOS/vera-magicpin-bot.git](https://github.com/AnuragMacOS/vera-magicpin-bot.git)
cd vera-magicpin-bot
pip install -r requirements.txt
cp .env.example .env
```

Add `GROQ_API_KEY` and `GEMINI_API_KEY` to `.env`, then start the server:

```bash
uvicorn bot:app --host 0.0.0.0 --port 8080
```

## Project Structure

```text
bot.py                  # FastAPI routes & tick scheduler
vera_bot/
  ├── store.py          # Context store, diffing, cache, SQLite WAL
  ├── llm_client.py     # Groq -> Gemini HTTP client
  ├── composer.py       # Prompt builder, verifier, fallback templates
  └── reply_engine.py   # Multi-turn reply logic
```
