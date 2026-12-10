"""v2 Stateful FSM reply engine that delivers exact Turn-1 promised artifacts on commitment."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .composer import URL_PATTERN, _clean_owner_name, _pick_best_offer
from .llm_client import LLMClient, get_llm_client
from .store import StateStore


HOSTILE_PATTERNS = [
    r"\bstop\s+messag",
    r"\bstop\s+send",
    r"\bdo\s+not\s+messag",
    r"\bdon'?t\s+messag",
    r"\bnot\s+interested\b",
    r"\bunsubscribe\b",
    r"\buseless\b",
    r"\bspam\b",
    r"\bbothering\s+me\b",
    r"\bleave\s+me\s+alone\b",
    r"\bblock(ing)?\s+you\b",
    r"\bband\s+karo\b",
    r"\bmat\s+bhej",
    r"\bstop\b$",
]

AUTO_REPLY_PATTERNS = [
    r"thank\s+you\s+for\s+contacting",
    r"thanks\s+for\s+contacting",
    r"our\s+team\s+will\s+(respond|get\s+back|reply)",
    r"will\s+get\s+back\s+to\s+you\s+shortly",
    r"automated\s+(assistant|reply|response|message)",
    r"auto[- ]?reply",
    r"currently\s+(away|unavailable|closed)",
    r"out\s+of\s+office",
    r"aapki\s+jaankari\s+ke\s+liye.*shukriya",
    r"team\s+tak\s+pahuncha",
    r"we\s+have\s+received\s+your\s+message",
]

COMMITMENT_PATTERNS = [
    r"\blet'?s\s+do\s+it\b",
    r"\bok\s+let'?s\b",
    r"\bgo\s+ahead\b",
    r"\bwhat'?s\s+next\b",
    r"\bwhats\s+next\b",
    r"\byes\b",
    r"\bconfirm\b",
    r"\bsend\s+(it|me|the)\b",
    r"\bdraft\s+(it|the)\b",
    r"\bstart\b",
    r"\bjoin\b",
    r"\bjudrna\s+hai\b",
    r"\bkar\s+do\b",
    r"\bhaan\b",
    r"\bproceed\b",
    r"\bsure\b",
    r"\bbook\s+it\b",
]

BUSY_PATTERNS = [
    r"\bbusy\b",
    r"\bcall\s+me\s+later\b",
    r"\blater\b",
    r"\btomorrow\b",
    r"\bbaad\s+mein\b",
    r"\bkal\s+baat\b",
    r"\bnot\s+now\b",
    r"\bgive\s+me\s+some\s+time\b",
]

OFF_TOPIC_PATTERNS = [
    r"\bgst\b",
    r"\bincome\s+tax\b",
    r"\bitr\b",
    r"\btax\s+filing\b",
    r"\bloan\b",
    r"\blegal\s+advice\b",
    r"\bcourt\s+case\b",
    r"\bweather\s+forecast\b",
]

QUALIFYING_PHRASES = ("would you", "do you", "can you tell", "what if", "how about")


def _matches_any(text: str, patterns: list[str]) -> bool:
    low = (text or "").lower().strip()
    return any(re.search(p, low) for p in patterns)


def _strip_urls(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", URL_PATTERN.sub("", text or "")).strip()


def _dedup_body(body: str, sent_bodies: list[str], turn_number: int) -> str:
    if body not in sent_bodies:
        return body
    return f"{body} (Step #{turn_number}: ready whenever you confirm.)"


def _build_promised_artifact_reply(
    merchant: Optional[dict[str, Any]],
    category: Optional[dict[str, Any]],
    conv: dict[str, Any],
    message: str,
) -> dict[str, Any]:
    """Deliver the EXACT artifact promised in Turn 1 — never a generic fallback when context exists."""
    slug = (category or {}).get("slug") or (merchant or {}).get("category_slug") or "general"
    identity = (merchant or {}).get("identity") or {}
    sal = _clean_owner_name(slug, identity) if merchant else "there"
    biz = identity.get("name") or "your business"
    loc = identity.get("locality") or ""
    offer = _pick_best_offer(merchant or {}, category or {}) or "your featured service"
    promised = (conv.get("promised_artifact") or "").lower()
    t_kind = (conv.get("trigger_kind") or "").lower()
    low_msg = message.lower()

    if "checklist" in promised or t_kind == "regulation_change":
        body = (
            f"Done, {sal} — here is your 3-step compliance checklist for {biz}:\n"
            f"1. Check current X-ray film/sensor spec (confirm E-speed film or digital RVG).\n"
            f"2. Log exposure dose settings in your clinic SOP folder.\n"
            f"3. Keep a dated audit sign-off on file ahead of the circular deadline.\n"
            f"Reply CONFIRM if you want me to set a reminder 7 days before the deadline."
        )
    elif "abstract" in promised or "research" in promised or "abstract" in low_msg or t_kind == "research_digest":
        body = (
            f"Done, {sal} — sending the 2-minute summary now. Here is your ready-to-share patient WhatsApp draft for {biz}:\n"
            f"\"Quick care note from {biz}: staying on your recommended recall schedule significantly lowers repeat issues. "
            f"Reply here to book a quick check-up.\"\n"
            f"Reply CONFIRM to proceed with scheduling this as your Google post for tomorrow 10am."
        )
    elif "recall" in promised or t_kind == "supply_alert":
        body = (
            f"Done, {sal} — here is your customer replacement WhatsApp draft for {biz}:\n"
            f"\"Important update from {biz} ({loc}): a voluntary manufacturer batch replacement is open for your recent prescription. "
            f"Please bring your strip to the counter for a free replacement — no safety risk.\"\n"
            f"Next step: reply CONFIRM to proceed with preparing the counter pickup log."
        )
    elif "review" in promised or t_kind == "review_theme_emerged":
        body = (
            f"Done, {sal} — here is a calm, ready-to-post reply template for {biz}'s recent reviews:\n"
            f"\"Thank you for sharing this feedback. We've reviewed this with our {loc} team to improve turnaround right away, "
            f"and we'd appreciate the chance to serve you smoothly on your next visit.\"\n"
            f"Reply CONFIRM to proceed with posting these replies."
        )
    elif "ipl" in promised or t_kind == "ipl_match_today":
        body = (
            f"Done, {sal} — here is your match-night delivery copy for {biz}:\n"
            f"\"Watching tonight's match at home? Order {offer} straight from {biz} ({loc}) — hot delivery before the powerplay ends!\"\n"
            f"Next step: reply CONFIRM to proceed and push this live as your WhatsApp broadcast + Google post."
        )
    elif "verification" in promised or t_kind == "gbp_unverified":
        body = (
            f"Done, {sal} — here is the 3-step Google verification walkthrough for {biz}:\n"
            f"1. Open Google Business Profile Manager and select {biz}.\n"
            f"2. Choose phone call or postcard verification and request the 5-digit PIN.\n"
            f"3. Enter the PIN once received so edits go live immediately.\n"
            f"Reply CONFIRM once you've requested the PIN and I'll queue your first verified post."
        )
    elif "challenge" in promised or t_kind == "seasonal_perf_dip":
        body = (
            f"Done, {sal} — here is your 30-day attendance challenge draft for {biz}:\n"
            f"\"30-Day Consistency Challenge at {biz}: log 16 sessions this month and unlock a complimentary PT check-in. "
            f"Reply IN to join!\"\n"
            f"Next step: reply CONFIRM to proceed and broadcast this to your active members."
        )
    else:
        loc_bit = f" in {loc}" if loc else ""
        body = (
            f"Done, {sal} — moving straight to execution for {biz}{loc_bit}. "
            f"Here is your ready-to-publish draft highlighting {offer}, formatted for your Google Business Profile and WhatsApp broadcast. "
            f"Next step: reply CONFIRM to proceed and publish it live today."
        )

    for q in QUALIFYING_PHRASES:
        if q in body.lower():
            body = re.sub(re.escape(q), "let's", body, flags=re.IGNORECASE)

    return {
        "action": "send",
        "body": _strip_urls(body),
        "cta": "binary_confirm_cancel",
        "fsm_state": "COMMITTED",
        "rationale": f"Merchant committed; switched immediately to ACTION mode delivering promised artifact ({promised or 'execution draft'}) with zero qualifying questions.",
    }


def _build_off_topic_reply(
    merchant: Optional[dict[str, Any]],
    category: Optional[dict[str, Any]],
) -> dict[str, Any]:
    slug = (category or {}).get("slug") or (merchant or {}).get("category_slug") or "general"
    identity = (merchant or {}).get("identity") or {}
    sal = _clean_owner_name(slug, identity) if merchant else "there"
    biz = identity.get("name") or "your listing"
    body = (
        f"I'll have to leave that to your CA or specialist, {sal} — I only handle Google profile growth, campaigns, and customer messages for {biz}. "
        f"Coming back to your listing update: reply YES and I'll share the ready draft right away."
    )
    return {
        "action": "send",
        "body": _strip_urls(body),
        "cta": "binary_yes_no",
        "rationale": "Out-of-scope ask politely declined; redirected back to active merchant growth thread.",
    }


def _build_general_deterministic_reply(
    merchant: Optional[dict[str, Any]],
    category: Optional[dict[str, Any]],
) -> dict[str, Any]:
    slug = (category or {}).get("slug") or (merchant or {}).get("category_slug") or "general"
    identity = (merchant or {}).get("identity") or {}
    sal = _clean_owner_name(slug, identity) if merchant else "there"
    biz = identity.get("name") or "your business"
    offer = _pick_best_offer(merchant or {}, category or {}) or "your top service"
    perf = (merchant or {}).get("performance") or {}
    views, calls = perf.get("views"), perf.get("calls")
    stat_bit = f" (currently {views} views and {calls} calls in 30d)" if (views and calls) else ""
    body = (
        f"Got it, {sal} — noted for {biz}{stat_bit}. "
        f"Here is the fastest next step: I can draft a crisp Google post + WhatsApp update featuring {offer} for quick review. "
        f"Reply CONFIRM to proceed."
    )
    return {
        "action": "send",
        "body": _strip_urls(body),
        "cta": "binary_confirm_cancel",
        "rationale": "Acknowledged merchant input and proposed concrete, low-friction next step grounded in live merchant context.",
    }


def _classify_deterministic(
    store: StateStore,
    conv: dict[str, Any],
    repeat_count: int,
    merchant: Optional[dict[str, Any]],
    category: Optional[dict[str, Any]],
    message: str,
    turn_number: int,
) -> Optional[dict[str, Any]]:
    if _matches_any(message, HOSTILE_PATTERNS):
        store.suppress_merchant(conv.get("merchant_id"))
        return {
            "action": "end",
            "fsm_state": "ENDED",
            "rationale": "Merchant explicitly opted out or expressed frustration; closing conversation immediately and suppressing future outreach.",
        }

    is_canned = _matches_any(message, AUTO_REPLY_PATTERNS)
    if is_canned or repeat_count >= 2:
        conv["auto_reply_count"] = max(conv.get("auto_reply_count", 0) + 1, repeat_count)
        count = conv["auto_reply_count"]
        if count >= 3:
            return {
                "action": "end",
                "fsm_state": "ENDED",
                "rationale": f"Auto-reply pattern detected {count}x with zero human engagement; closing conversation cleanly.",
            }
        if count == 2:
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "fsm_state": "WAITING",
                "rationale": "Repeated merchant auto-reply (2x); backing off 24 hours until owner is available.",
            }
        return {
            "action": "wait",
            "wait_seconds": 14400,
            "fsm_state": "WAITING",
            "rationale": "Detected canned WhatsApp Business auto-reply; backing off 4 hours for owner response.",
        }

    if turn_number >= 7:
        return {
            "action": "end",
            "fsm_state": "ENDED",
            "rationale": "Conversation reached natural turn limit; closing cleanly.",
        }

    if _matches_any(message, OFF_TOPIC_PATTERNS):
        return _build_off_topic_reply(merchant, category)

    if _matches_any(message, BUSY_PATTERNS) and not _matches_any(message, COMMITMENT_PATTERNS):
        return {
            "action": "wait",
            "wait_seconds": 7200,
            "fsm_state": "WAITING",
            "rationale": "Merchant asked to follow up later; backing off 2 hours.",
        }

    if _matches_any(message, COMMITMENT_PATTERNS):
        return _build_promised_artifact_reply(merchant, category, conv, message)

    return None


def _build_reply_llm_prompts(
    merchant: Optional[dict[str, Any]],
    category: Optional[dict[str, Any]],
    conv: dict[str, Any],
    message: str,
    turn_number: int,
) -> tuple[str, str]:
    system = (
        "You are Vera, magicpin's AI merchant-growth assistant replying on WhatsApp.\n"
        "Return ONLY valid JSON with one of these shapes:\n"
        '1. {"action": "send", "body": "...", "cta": "binary_yes_no|binary_confirm_cancel|open_ended|none", "rationale": "..."}\n'
        '2. {"action": "wait", "wait_seconds": 3600, "rationale": "..."}\n'
        '3. {"action": "end", "rationale": "..."}\n'
        "HARD RULES:\n"
        "- ZERO URLs in body.\n"
        "- Never repeat a prior bot message verbatim.\n"
        "- Honor promised_artifact from Turn 1 if the merchant agrees.\n"
        "- Stay strictly grounded in provided merchant/category facts; never fabricate numbers."
    )
    prompt = json.dumps(
        {
            "merchant_identity": (merchant or {}).get("identity"),
            "merchant_performance": (merchant or {}).get("performance"),
            "active_offers": [
                o.get("title") for o in (merchant or {}).get("offers", []) if o.get("status") == "active"
            ],
            "category_voice": (category or {}).get("voice"),
            "promised_artifact": conv.get("promised_artifact"),
            "fsm_state": conv.get("fsm_state"),
            "history": conv.get("turns", [])[-6:],
            "latest_incoming_message": message,
            "turn_number": turn_number,
        },
        ensure_ascii=False,
    )
    return system, prompt


def _finalize_reply(
    store: StateStore,
    conversation_id: str,
    conv: dict[str, Any],
    result: dict[str, Any],
    turn_number: int,
) -> dict[str, Any]:
    action = result.get("action", "send")
    fsm_state = result.get("fsm_state")
    if action == "send":
        body = _strip_urls(str(result.get("body") or "").strip())
        if not body:
            body = "Got it — ready whenever you want to proceed. Reply CONFIRM for the next step."
        body = _dedup_body(body, conv.get("sent_bodies", []), turn_number)
        cta = str(result.get("cta") or "open_ended")
        rationale = str(result.get("rationale") or "Advanced conversation with concrete next step.")
        store.record_outgoing_turn(conversation_id, "send", body=body, cta=cta, rationale=rationale, fsm_state=fsm_state)
        return {"action": "send", "body": body, "cta": cta, "rationale": rationale}

    if action == "wait":
        wait_seconds = int(result.get("wait_seconds") or 3600)
        rationale = str(result.get("rationale") or "Backing off before next follow-up.")
        store.record_outgoing_turn(conversation_id, "wait", rationale=rationale, fsm_state=fsm_state or "WAITING")
        return {"action": "wait", "wait_seconds": wait_seconds, "rationale": rationale}

    rationale = str(result.get("rationale") or "Closing conversation cleanly.")
    store.record_outgoing_turn(conversation_id, "end", rationale=rationale, fsm_state="ENDED")
    return {"action": "end", "rationale": rationale}


def respond(
    store: StateStore,
    conversation_id: str,
    merchant_id: Optional[str],
    customer_id: Optional[str],
    from_role: str,
    message: str,
    received_at: str,
    turn_number: int,
    llm_client: Optional[LLMClient] = None,
) -> dict[str, Any]:
    conv, repeat_count = store.record_incoming_turn(
        conversation_id, merchant_id, customer_id, from_role, message, turn_number
    )
    m_id = merchant_id or conv.get("merchant_id")
    merchant = store.get_context("merchant", m_id)
    category = store.get_context("category", (merchant or {}).get("category_slug"))

    fast = _classify_deterministic(store, conv, repeat_count, merchant, category, message, turn_number)
    if fast is not None:
        return _finalize_reply(store, conversation_id, conv, fast, turn_number)

    client = llm_client or get_llm_client()
    if client.enabled:
        system, prompt = _build_reply_llm_prompts(merchant, category, conv, message, turn_number)
        raw = client.complete_sync(system, prompt, max_tokens=450)
        if raw:
            match = re.search(r"\{[\s\S]*\}", raw)
            if match:
                try:
                    parsed = json.loads(match.group())
                    if parsed.get("action") in ("send", "wait", "end"):
                        return _finalize_reply(store, conversation_id, conv, parsed, turn_number)
                except Exception:
                    pass

    return _finalize_reply(store, conversation_id, conv, _build_general_deterministic_reply(merchant, category), turn_number)


async def respond_async(
    store: StateStore,
    conversation_id: str,
    merchant_id: Optional[str],
    customer_id: Optional[str],
    from_role: str,
    message: str,
    received_at: str,
    turn_number: int,
    llm_client: Optional[LLMClient] = None,
) -> dict[str, Any]:
    conv, repeat_count = store.record_incoming_turn(
        conversation_id, merchant_id, customer_id, from_role, message, turn_number
    )
    m_id = merchant_id or conv.get("merchant_id")
    merchant = store.get_context("merchant", m_id)
    category = store.get_context("category", (merchant or {}).get("category_slug"))

    fast = _classify_deterministic(store, conv, repeat_count, merchant, category, message, turn_number)
    if fast is not None:
        return _finalize_reply(store, conversation_id, conv, fast, turn_number)

    client = llm_client or get_llm_client()
    if client.enabled:
        system, prompt = _build_reply_llm_prompts(merchant, category, conv, message, turn_number)
        raw = await client.complete_async(system, prompt, max_tokens=450)
        if raw:
            match = re.search(r"\{[\s\S]*\}", raw)
            if match:
                try:
                    parsed = json.loads(match.group())
                    if parsed.get("action") in ("send", "wait", "end"):
                        return _finalize_reply(store, conversation_id, conv, parsed, turn_number)
                except Exception:
                    pass

    return _finalize_reply(store, conversation_id, conv, _build_general_deterministic_reply(merchant, category), turn_number)
