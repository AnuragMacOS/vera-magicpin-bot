# Vera

> A WhatsApp messaging API for merchant and customer outreach, built with FastAPI, SQLite WAL, and Groq with Gemini failover.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![Storage](https://img.shields.io/badge/Storage-SQLite%20WAL-003B57?style=flat&logo=sqlite&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Groq%20%2B%20Gemini-EA4335?style=flat)
![Deploy](https://img.shields.io/badge/Deploy-Render-46E3B7?style=flat&logo=render&logoColor=black)

---

## What It Does

Vera receives category, merchant, customer, and trigger contexts over HTTP, picks the top triggers per tick, writes grounded WhatsApp messages, and handles follow-up replies.

It keeps routing and validation in Python around the LLM calls:

1. **State and version tracking (`vera_bot/store.py`):** Holds contexts in memory backed by SQLite in WAL mode (`vera_state.db`). It rejects stale versions with `409`, diffs updated payloads to surface new items, and caches composed messages by SHA-256 hash.
2. **Trigger ranking (`bot.py`):** Ranks available triggers on `/v1/tick` with a max-heap by urgency, fresh updates, and expiry time. Each tick caps output at 20 actions and enforces an 18-second deadline.
3. **LLM failover (`vera_bot/llm_client.py`):** Calls Groq (`openai/gpt-oss-120b`) at `temperature=0.0` over `httpx` with no vendor SDKs, fails over to Gemini (`gemini-2.5-flash`) through a per-provider circuit breaker, and falls back to deterministic Python templates if both APIs fail or time out.
4. **Verification and replies (`vera_bot/composer.py`, `vera_bot/reply_engine.py`):** Checks generated messages against source numbers, banned phrases, and URLs before sending. The reply engine tracks promised follow-ups across turns, handles WhatsApp auto-replies, and stops on opt-outs.

---

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/v1/healthz` | Server uptime and loaded context counts |
| `GET` | `/v1/metadata` | Team metadata and active model chain |
| `POST` | `/v1/context` | Push or update category, merchant, customer, or trigger data |
| `POST` | `/v1/tick` | Rank triggers and return up to 20 WhatsApp actions |
| `POST` | `/v1/reply` | Handle merchant or customer replies in a conversation |
| `POST` | `/v1/teardown` | Clear in-memory and SQLite state |

`bot.py` also exposes `compose(category, merchant, trigger, customer=None)` for direct module calls.

---

## Run Locally

```bash
git clone https://github.com/AnuragMacOS/vera-magicpin-bot.git
cd vera-magicpin-bot
pip install -r requirements.txt
cp .env.example .env
```

Add your `GEMINI_API_KEY` and `GROQ_API_KEY` to `.env`, then start the server:

```bash
uvicorn bot:app --host 0.0.0.0 --port 8080
```

To run the local test suite against an expanded challenge dataset directory:

```bash
python test_local.py /path/to/challenge/expanded
```

---

## Project Layout

```text
.
├── bot.py                  # FastAPI routes, tick scheduler, standalone compose()
├── vera_bot/
│   ├── store.py            # In-memory store + SQLite WAL persistence
│   ├── llm_client.py       # Groq -> Gemini httpx router + circuit breaker
│   ├── composer.py         # Message generation and output checks
│   └── reply_engine.py     # Multi-turn reply state machine
├── test_local.py           # Local verification suite
├── generate_submission.py  # Submission output builder
├── Dockerfile              # Container build for Render / Railway
└── render.yaml             # Render service config
```
