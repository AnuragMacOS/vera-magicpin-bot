"""Vera by magicpin v2 — FastAPI Bot Server & Standalone compose() Module.

Exposes all 5 required endpoints:
  - GET  /v1/healthz
  - GET  /v1/metadata
  - POST /v1/context
  - POST /v1/tick
  - POST /v1/reply
  - POST /v1/teardown (state cleanup hook)

Run locally:
  uvicorn bot:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import asyncio
import heapq
import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from vera_bot.composer import compose as _compose_sync, compose_async
from vera_bot.llm_client import get_llm_client, load_local_dotenv
from vera_bot.reply_engine import respond_async
from vera_bot.store import StateStore, utc_now_iso


load_local_dotenv()

MAX_ACTIONS_PER_TICK = 20
TICK_HARD_DEADLINE_SECONDS = float(os.getenv("TICK_DEADLINE_SECONDS", "18.0"))

app = FastAPI(title="Vera Merchant AI Engine v2", version="2.0.0")
store = StateStore()


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Standalone deterministic compose(category, merchant, trigger, customer?) contract."""
    result = _compose_sync(category, merchant, trigger, customer)
    return {
        "body": result["body"],
        "cta": result["cta"],
        "send_as": result["send_as"],
        "suppression_key": result["suppression_key"],
        "rationale": result["rationale"],
    }


class ContextPush(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str = Field(default_factory=utc_now_iso)


class TickRequest(BaseModel):
    now: str = Field(default_factory=utc_now_iso)
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: str = Field(default_factory=utc_now_iso)
    turn_number: int = 2


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


@app.get("/")
async def root():
    return {
        "service": "Vera Merchant AI Engine v2",
        "status": "ok",
        "model_chain": get_llm_client().model_label,
        "endpoints": [
            "GET /v1/healthz",
            "GET /v1/metadata",
            "POST /v1/context",
            "POST /v1/tick",
            "POST /v1/reply",
        ],
    }


@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": store.uptime_seconds(),
        "contexts_loaded": store.counts(),
    }


@app.get("/v1/metadata")
async def metadata():
    client = get_llm_client()
    members = [m.strip() for m in os.getenv("TEAM_MEMBERS", "Anurag").split(",") if m.strip()]
    return {
        "team_name": os.getenv("TEAM_NAME", "Vera Core Engine"),
        "team_members": members,
        "model": client.model_label,
        "approach": (
            "Lean hybrid 4-context engine: version-diffing + max-heap trigger ranking + "
            "Gemini-to-Groq temperature=0 failover + numeric/URL/taboo verifier + "
            "promised-artifact FSM + SHA-256 LRU cache + SQLite WAL recovery"
        ),
        "contact_email": os.getenv("CONTACT_EMAIL", "contact@example.com"),
        "version": "2.0.0",
        "submitted_at": os.getenv("SUBMITTED_AT", "2026-12-10T09:30:00Z"),
    }


@app.post("/v1/context")
async def push_context(body: ContextPush):
    accepted, resp = store.upsert_context(
        scope=body.scope,
        context_id=body.context_id,
        version=body.version,
        payload=body.payload,
        delivered_at=body.delivered_at,
    )
    if not accepted:
        status_code = 400 if resp.get("reason") == "invalid_scope" else 409
        return JSONResponse(status_code=status_code, content=resp)
    return resp


@app.post("/v1/tick")
async def tick(body: TickRequest):
    tick_start = time.monotonic()
    now_dt = _parse_iso(body.now)

    # Max-heap (negated priority tuple) to rank triggers by urgency, Phase 3 freshness, and expiry proximity
    heap: list[tuple[int, int, float, str, dict, dict, dict, Optional[dict], list[str]]] = []

    for trg_id in body.available_triggers:
        trg = store.get_context("trigger", trg_id)
        if not trg:
            continue

        exp_dt = _parse_iso(trg.get("expires_at"))
        if now_dt and exp_dt and exp_dt < now_dt:
            continue

        merchant_id = trg.get("merchant_id")
        if not merchant_id:
            continue

        merchant = store.get_context("merchant", merchant_id)
        if not merchant:
            continue

        cat_slug = merchant.get("category_slug")
        category = store.get_context("category", cat_slug)
        if not category:
            continue

        customer_id = trg.get("customer_id")
        customer = store.get_context("customer", customer_id) if customer_id else None
        if customer and (customer.get("preferences") or {}).get("reminder_opt_in") is False:
            continue

        supp_key = trg.get("suppression_key") or f"{trg.get('kind', 'trg')}:{merchant_id}:{trg_id}"
        if store.is_suppressed(supp_key, merchant_id, customer_id):
            continue

        fresh_deltas = store.get_fresh_deltas(cat_slug, merchant_id)
        urgency = int(trg.get("urgency") or 2)
        has_delta = 1 if fresh_deltas else 0
        exp_secs = (exp_dt - now_dt).total_seconds() if (exp_dt and now_dt) else 9e9

        heapq.heappush(
            heap,
            (-urgency, -has_delta, exp_secs, trg_id, trg, merchant, category, customer, fresh_deltas),
        )

    selected = []
    seen_recipients: set[str] = set()
    while heap and len(selected) < MAX_ACTIONS_PER_TICK:
        _, _, _, trg_id, trg, merchant, category, customer, fresh_deltas = heapq.heappop(heap)
        m_id = merchant.get("merchant_id") or trg.get("merchant_id")
        c_id = trg.get("customer_id")
        recipient_key = f"{m_id}|{c_id or ''}"
        if recipient_key in seen_recipients:
            continue
        seen_recipients.add(recipient_key)
        selected.append((trg_id, trg, merchant, category, customer, fresh_deltas))

    sem = asyncio.Semaphore(8)

    async def _run_one(
        trg_id: str,
        trg: dict,
        merchant: dict,
        category: dict,
        customer: Optional[dict],
        fresh_deltas: list[str],
    ) -> dict[str, Any]:
        m_id = trg.get("merchant_id") or merchant.get("merchant_id")
        c_id = trg.get("customer_id")
        cat_slug = category.get("slug") or merchant.get("category_slug") or ""

        # Check SHA-256 deterministic LRU cache first
        ckey = store.cache_key(cat_slug, m_id, trg_id, c_id)
        cached = store.get_cached_composition(ckey)

        if cached is not None:
            composed = cached
        else:
            remaining = TICK_HARD_DEADLINE_SECONDS - (time.monotonic() - tick_start)
            async with sem:
                if remaining > 2.0:
                    try:
                        composed = await asyncio.wait_for(
                            compose_async(category, merchant, trg, customer, fresh_deltas=fresh_deltas),
                            timeout=remaining,
                        )
                    except asyncio.TimeoutError:
                        composed = await compose_async(
                            category, merchant, trg, customer, fresh_deltas=fresh_deltas, force_deterministic=True
                        )
                else:
                    composed = await compose_async(
                        category, merchant, trg, customer, fresh_deltas=fresh_deltas, force_deterministic=True
                    )
            store.set_cached_composition(ckey, composed)

        conv_id = store.next_conversation_id(m_id, trg.get("kind", "msg"), c_id)
        store.start_conversation(
            conversation_id=conv_id,
            merchant_id=m_id,
            customer_id=c_id,
            trigger_id=trg_id,
            trigger_kind=trg.get("kind", ""),
            send_as=composed["send_as"],
            body=composed["body"],
            cta=composed["cta"],
            suppression_key=composed["suppression_key"],
            rationale=composed["rationale"],
            promised_artifact=composed.get("promised_artifact", ""),
        )
        return {
            "conversation_id": conv_id,
            "merchant_id": m_id,
            "customer_id": c_id,
            "send_as": composed["send_as"],
            "trigger_id": trg_id,
            "template_name": composed["template_name"],
            "template_params": composed["template_params"],
            "body": composed["body"],
            "cta": composed["cta"],
            "suppression_key": composed["suppression_key"],
            "rationale": composed["rationale"],
        }

    actions = await asyncio.gather(*(_run_one(*item) for item in selected))
    return {"actions": list(actions)}


@app.post("/v1/reply")
async def reply(body: ReplyRequest):
    return await respond_async(
        store=store,
        conversation_id=body.conversation_id,
        merchant_id=body.merchant_id,
        customer_id=body.customer_id,
        from_role=body.from_role,
        message=body.message,
        received_at=body.received_at,
        turn_number=body.turn_number,
    )


@app.post("/v1/teardown")
async def teardown():
    store.clear()
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("bot:app", host="0.0.0.0", port=port, reload=False)
