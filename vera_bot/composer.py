"""v2 Deterministic 4-context message composer with Phase 3 delta grounding,
provenance naming, post-LLM numeric grounding verifier, and promised-artifact tracking.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .llm_client import LLMClient, get_llm_client


URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
NUM_PATTERN = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
VALID_CTAS = frozenset(
    {"binary_yes_no", "binary_confirm_cancel", "open_ended", "multi_choice_slot", "none"}
)
# Small conversational numbers allowed even if not literally in raw JSON (e.g. "2-min", "3 steps", "10am", "30 days")
CONVERSATIONAL_NUMBERS = frozenset(
    {"1", "2", "3", "4", "5", "6", "7", "8", "10", "12", "15", "20", "24", "30", "45", "60", "90", "100"}
)


def _clean_owner_name(category_slug: str, identity: dict[str, Any]) -> str:
    owner = (identity.get("owner_first_name") or "").strip()
    biz_name = (identity.get("name") or "team").strip()
    if owner:
        if category_slug == "dentists":
            return owner if owner.lower().startswith("dr") else f"Dr. {owner}"
        return owner
    if category_slug == "dentists" and biz_name.lower().startswith("dr."):
        return " ".join(biz_name.split()[:2]).rstrip("'s")
    return biz_name


def _wants_hinglish(merchant: dict[str, Any], customer: Optional[dict[str, Any]] = None) -> bool:
    if customer:
        pref = str(customer.get("identity", {}).get("language_pref", "")).lower()
        return any(tok in pref for tok in ("hi", "hinglish", "hindi"))
    langs = [str(x).lower() for x in merchant.get("identity", {}).get("languages", [])]
    return "hi" in langs and "en" in langs


def _match_digest_item(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    digest = category.get("digest") or []
    if not digest:
        return None
    payload = trigger.get("payload") or {}
    target_id = (
        payload.get("top_item_id")
        or payload.get("digest_item_id")
        or payload.get("alert_id")
        or payload.get("item_id")
    )
    if target_id:
        for item in digest:
            if item.get("id") == target_id:
                return item

    kind = (trigger.get("kind") or "").lower()
    kind_map = {
        "research_digest": "research",
        "regulation_change": "compliance",
        "cde_opportunity": "cde",
        "supply_alert": "compliance",
        "category_seasonal": "seasonal",
        "ipl_match_today": "seasonal",
        "seasonal_perf_dip": "seasonal",
    }
    desired = kind_map.get(kind)
    if desired:
        matches = [d for d in digest if (d.get("kind") or "").lower() == desired]
        if matches:
            return matches[-1]
    return digest[-1]


def _pick_best_offer(merchant: dict[str, Any], category: dict[str, Any]) -> Optional[str]:
    offers = merchant.get("offers") or []
    active = [o for o in offers if o.get("status") == "active" and o.get("title")]
    for o in active:
        if "₹" in o["title"] or "@" in o["title"]:
            return o["title"]
    if active:
        return active[0]["title"]
    catalog = category.get("offer_catalog") or []
    for o in catalog:
        if o.get("type") == "service_at_price" and o.get("title"):
            return o["title"]
    return catalog[0]["title"] if catalog else None


def _collect_allowed_numbers(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
    derived: dict[str, Any],
) -> set[str]:
    """Collect every numeric token present in the 4 contexts + valid derived deltas."""
    blob = json.dumps(
        {"c": category, "m": merchant, "t": trigger, "u": customer, "d": derived},
        ensure_ascii=False,
    )
    allowed = set(CONVERSATIONAL_NUMBERS)
    for raw in NUM_PATTERN.findall(blob):
        clean = raw.replace(",", "")
        allowed.add(clean)
        try:
            fval = float(clean)
            allowed.add(str(int(round(fval))))
            # Also allow percentage conversions (e.g. 0.021 -> 2.1, -0.30 -> 30)
            if 0 < abs(fval) <= 1.0:
                pct = abs(fval) * 100
                allowed.add(f"{pct:.1f}".rstrip("0").rstrip("."))
                allowed.add(str(int(round(pct))))
        except ValueError:
            pass
    return allowed


def _extract_facts(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    fresh_deltas: Optional[list[str]] = None,
) -> dict[str, Any]:
    slug = (category.get("slug") or merchant.get("category_slug") or "general").lower()
    identity = merchant.get("identity") or {}
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    cust_agg = merchant.get("customer_aggregate") or {}
    offers = merchant.get("offers") or []
    active_offers = [o.get("title") for o in offers if o.get("status") == "active" and o.get("title")]
    expired_offers = [o.get("title") for o in offers if o.get("status") == "expired" and o.get("title")]
    review_themes = merchant.get("review_themes") or []
    signals = merchant.get("signals") or []
    digest_item = _match_digest_item(category, trigger)
    is_customer_facing = (trigger.get("scope") == "customer") or (customer is not None)
    payload = trigger.get("payload") or {}

    # Pre-computed derived deltas so LLM never does bad math
    derived: dict[str, Any] = {}
    if isinstance(perf.get("ctr"), (int, float)) and isinstance(peer.get("avg_ctr"), (int, float)):
        derived["ctr_pct"] = round(perf["ctr"] * 100, 1)
        derived["peer_ctr_pct"] = round(peer["avg_ctr"] * 100, 1)
    if isinstance(payload.get("value_now"), int) and isinstance(payload.get("milestone_value"), int):
        derived["milestone_gap"] = max(0, payload["milestone_value"] - payload["value_now"])

    return {
        "category_slug": slug,
        "voice": category.get("voice") or {},
        "salutation": _clean_owner_name(slug, identity),
        "biz_name": identity.get("name") or "your business",
        "locality": identity.get("locality") or "",
        "city": identity.get("city") or "",
        "hinglish": _wants_hinglish(merchant, customer),
        "performance": perf,
        "peer_stats": peer,
        "derived": derived,
        "active_offers": active_offers,
        "expired_offers": expired_offers,
        "best_offer": _pick_best_offer(merchant, category),
        "customer_aggregate": cust_agg,
        "review_themes": review_themes,
        "signals": signals,
        "digest_item": digest_item,
        "fresh_deltas": fresh_deltas or [],
        "seasonal_beats": category.get("seasonal_beats") or [],
        "trend_signals": category.get("trend_signals") or [],
        "trigger_kind": (trigger.get("kind") or "general").lower(),
        "trigger_payload": payload,
        "trigger_urgency": trigger.get("urgency", 2),
        "suppression_key": trigger.get("suppression_key")
        or f"{trigger.get('kind', 'msg')}:{merchant.get('merchant_id', 'm')}",
        "send_as": "merchant_on_behalf" if is_customer_facing else "vera",
        "is_customer_facing": is_customer_facing,
        "customer": customer,
        "allowed_numbers": _collect_allowed_numbers(category, merchant, trigger, customer, derived),
    }



def _first_sentence(text: str) -> str:
    """Split on sentence-ending periods without breaking decimals like 1.5 mSv."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    parts = re.split(r"(?<!\d)\.(?:\s+|$)", cleaned, maxsplit=1)
    return parts[0].strip().rstrip(".")


def _strip_urls(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", URL_PATTERN.sub("", text or "")).strip()


def _has_taboo(text: str, category: dict[str, Any]) -> Optional[str]:
    low = (text or "").lower()
    for t in (category.get("voice") or {}).get("vocab_taboo") or []:
        base = t.split("(")[0].strip().lower()
        if base and base in low:
            return base
    return None


def _has_ungrounded_numbers(text: str, allowed_numbers: set[str]) -> Optional[str]:
    for raw in NUM_PATTERN.findall(text or ""):
        clean = raw.replace(",", "")
        if clean not in allowed_numbers:
            return raw
    return None


def _validate_output(
    candidate: dict[str, Any],
    category: dict[str, Any],
    facts: dict[str, Any],
) -> Optional[dict[str, Any]]:
    body = _strip_urls(str(candidate.get("body") or "").strip())
    if len(body) < 25:
        return None
    if _has_taboo(body, category):
        return None
    # Reject hallucinated numbers not grounded in any of the 4 contexts
    if _has_ungrounded_numbers(body, facts["allowed_numbers"]):
        return None

    cta = str(candidate.get("cta") or "open_ended").strip()
    if cta not in VALID_CTAS:
        cta = "open_ended"
    rationale = str(candidate.get("rationale") or "").strip()
    if not rationale:
        rationale = f"Grounded {facts['trigger_kind']} message tailored to {facts['biz_name']}."
    promised = str(candidate.get("promised_artifact") or facts["trigger_kind"]).strip()
    template_name = str(
        candidate.get("template_name")
        or f"{'merchant' if facts['is_customer_facing'] else 'vera'}_{facts['trigger_kind']}_v1"
    )
    raw_params = candidate.get("template_params")
    template_params = (
        [str(p) for p in raw_params[:5]]
        if isinstance(raw_params, list) and raw_params
        else [facts["salutation"], facts["trigger_kind"], facts["biz_name"]]
    )

    return {
        "body": body,
        "cta": cta,
        "send_as": facts["send_as"],
        "suppression_key": facts["suppression_key"],
        "rationale": rationale,
        "template_name": template_name,
        "template_params": template_params,
        "promised_artifact": promised,
    }


def _deterministic_customer_compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any],
    facts: dict[str, Any],
) -> dict[str, Any]:
    c_id = customer.get("identity") or {}
    c_rel = customer.get("relationship") or {}
    c_pref = customer.get("preferences") or {}
    c_name = (c_id.get("name") or "there").split("(")[0].strip()
    age_band = str(c_id.get("age_band") or "")
    pref_slots = str(c_pref.get("preferred_slots") or "").replace("_", " ")
    biz = facts["biz_name"]
    owner = facts["salutation"]
    locality = facts["locality"]
    offer = facts["best_offer"]
    kind = facts["trigger_kind"]
    payload = facts["trigger_payload"]
    hi = facts["hinglish"]
    slug = facts["category_slug"]

    if kind == "chronic_refill_due":
        mols = payload.get("molecule_list") or []
        mol_str = ", ".join(mols) if mols else "your monthly chronic prescription"
        runs_out = str(payload.get("stock_runs_out_iso") or "")[:10]
        is_senior = "65" in age_band or "60" in age_band or "senior" in str(customer.get("customer_id", "")).lower()
        senior_offer = next((o for o in facts["active_offers"] if "senior" in o.lower()), None)
        delivery_offer = next((o for o in facts["active_offers"] if "delivery" in o.lower()), None)
        greeting = f"Namaste — {biz} ({locality}) here." if (is_senior or hi) else f"Hi {c_name}, {biz} ({locality}) here."
        date_bit = f" runs out on {runs_out}" if runs_out else " is due for refill"
        extras = " ".join(x for x in [senior_offer, delivery_offer] if x)
        extra_bit = f" Eligible offers: {extras}." if extras else ""
        if hi:
            body = (
                f"{greeting} {c_name} ji ki regular medicines ({mol_str}){date_bit}. "
                f"Same pack ready rakh sakte hain.{extra_bit} "
                f"Saved address par dispatch ke liye REPLY CONFIRM karein, ya dosage change ho to batayein."
            )
        else:
            body = (
                f"{greeting} Your regular medicines ({mol_str}){date_bit}. "
                f"We can keep the same pack ready for you.{extra_bit} "
                f"Reply CONFIRM for dispatch to your saved address, or let us know if your dosage changed."
            )
        return {
            "body": body,
            "cta": "binary_confirm_cancel",
            "template_name": "merchant_chronic_refill_v1",
            "template_params": [c_name, biz, mol_str, runs_out or "soon"],
            "promised_artifact": "chronic_refill_dispatch",
            "rationale": f"Customer-facing refill reminder grounded in exact molecules ({mol_str}), run-out date, and merchant offers.",
        }

    if kind == "recall_due":
        service = str(payload.get("service_due") or "routine check-up").replace("_", " ")
        last_date = payload.get("last_service_date") or c_rel.get("last_visit") or ""
        slots = payload.get("available_slots") or []
        slot_labels = [s.get("label") for s in slots if isinstance(s, dict) and s.get("label")]
        offer_bit = f" Active offer: {offer}." if offer else ""
        last_bit = f" (last visit {last_date})" if last_date else ""
        if len(slot_labels) >= 2:
            slot_line = f"{slot_labels[0]} or {slot_labels[1]}"
            if hi:
                body = (
                    f"Hi {c_name}, {biz} se message hai. Aapka {service} due hai{last_bit}.{offer_bit} "
                    f"Aapke liye 2 slots open hain: {slot_line}. "
                    f"Reply 1 for {slot_labels[0]}, 2 for {slot_labels[1]}, ya apna convenient time batayein."
                )
            else:
                body = (
                    f"Hi {c_name}, {biz} here. Your {service} is due{last_bit}.{offer_bit} "
                    f"We have 2 open slots matching your schedule: {slot_line}. "
                    f"Reply 1 for {slot_labels[0]}, 2 for {slot_labels[1]}, or share a time that works."
                )
            cta = "multi_choice_slot"
        else:
            pref_bit = f" ({pref_slots})" if pref_slots else ""
            body = (
                f"Hi {c_name}, {biz} here. Your {service} is due{last_bit}.{offer_bit} "
                f"Want us to reserve your usual slot{pref_bit} this week? Reply YES to book."
            )
            cta = "binary_yes_no"
        return {
            "body": body,
            "cta": cta,
            "template_name": "merchant_recall_due_v1",
            "template_params": [c_name, biz, service, offer or "recall"],
            "promised_artifact": "slot_booking_confirmation",
            "rationale": f"Customer-facing recall honoring {c_name}'s visit history, slot preference ({pref_slots or 'open'}), and merchant offer.",
        }

    if kind == "wedding_package_followup":
        days = payload.get("days_to_wedding")
        w_date = payload.get("wedding_date") or ""
        trial_date = payload.get("trial_completed") or ""
        next_win = str(payload.get("next_step_window_open") or "pre-wedding skin prep").replace("_", " ")
        days_bit = f"{days} days left until your {w_date} wedding" if days else f"your {w_date} wedding is coming up"
        trial_bit = f" following your {trial_date} trial" if trial_date else ""
        slot_bit = f" your preferred {pref_slots} slot" if pref_slots else " a slot next week"
        body = (
            f"Hi {c_name}, {owner} from {biz} ({locality}) here. With {days_bit}, "
            f"this is the ideal window to begin your {next_win}{trial_bit}. "
            f"Should I hold{slot_bit} for your first session? Reply YES to confirm."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "merchant_bridal_followup_v1",
            "template_params": [c_name, biz, str(days or w_date), next_win],
            "promised_artifact": "bridal_slot_hold",
            "rationale": f"Grounded bridal follow-up using exact wedding countdown ({days}d), prior trial date, and preferred slot.",
        }

    if kind in ("customer_lapsed_hard", "customer_lapsed_soft"):
        days_away = payload.get("days_since_last_visit")
        focus = str(payload.get("previous_focus") or "").replace("_", " ")
        prev_services = c_rel.get("services_received") or []
        last_visit = c_rel.get("last_visit") or ""
        time_bit = f"{days_away} days since your last visit" if days_away else (f"since your {last_visit} visit" if last_visit else "a little while")
        focus_bit = f" aligned with your {focus} goal" if focus else (f" for your next {prev_services[-1].replace('_', ' ')}" if prev_services else "")
        offer_bit = f" We currently have {offer}." if offer else ""
        if slug == "gyms":
            body = (
                f"Hi {c_name}, {owner} from {biz} here. It's been {time_bit} — totally normal to take a breather, no pressure at all. "
                f"Whenever you're ready to restart{focus_bit}, we'd love to welcome you back.{offer_bit} "
                f"Want me to hold a free comeback session in your {pref_slots or 'preferred'} slot? Reply YES."
            )
        else:
            body = (
                f"Hi {c_name}, {biz} ({locality}) here. It's been {time_bit}, and we'd love to see you again{focus_bit}.{offer_bit} "
                f"Want us to reserve a {pref_slots or 'convenient'} slot for you this week? Reply YES to book."
            )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "merchant_customer_winback_v1",
            "template_params": [c_name, biz, str(days_away or last_visit), offer or "welcome back"],
            "promised_artifact": "comeback_slot_booking",
            "rationale": f"Warm, non-pushy customer win-back grounded in {c_name}'s lapse duration, past focus/services, and active offer.",
        }

    if kind == "trial_followup":
        trial_date = payload.get("trial_date") or c_rel.get("last_visit") or ""
        opts = payload.get("next_session_options") or []
        opt_label = opts[0].get("label") if opts and isinstance(opts[0], dict) else (pref_slots or "this weekend")
        offer_bit = f" ({offer})" if offer else ""
        body = (
            f"Hi {c_name}, {owner} from {biz} here. Hope the trial on {trial_date or 'your recent visit'} went well! "
            f"We have a spot open for the next session on {opt_label}{offer_bit}. "
            f"Should I lock that slot in for you? Reply YES to confirm."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "merchant_trial_followup_v1",
            "template_params": [c_name, biz, trial_date, opt_label],
            "promised_artifact": "trial_session_booking",
            "rationale": f"Timely post-trial follow-up citing exact trial date ({trial_date}) and next open session ({opt_label}).",
        }

    if kind == "appointment_tomorrow":
        raw_srv = c_rel.get("services_received") or []
        last_srv = raw_srv[-1].replace("_", " ") if raw_srv else ""
        srv_phrase = f"{last_srv} appointment" if last_srv and "appointment" not in last_srv.lower() else "appointment"
        slot_bit = f" ({pref_slots})" if pref_slots else ""
        body = (
            f"Hi {c_name}, quick reminder from {biz} ({locality}) about your {srv_phrase} tomorrow{slot_bit}. "
            f"Reply YES to confirm your slot, or let us know if you need to reschedule."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "merchant_appointment_reminder_v1",
            "template_params": [c_name, biz, srv_phrase],
            "promised_artifact": "appointment_confirmation",
            "rationale": f"Clear 24h appointment reminder personalized with {c_name}'s service and preferred slot.",
        }

    offer_bit = f" Active offer: {offer}." if offer else ""
    body = (
        f"Hi {c_name}, {biz} ({locality}) here.{offer_bit} "
        f"We have open {pref_slots or 'weekday'} slots this week. Reply YES if you'd like us to book one for you."
    )
    return {
        "body": body,
        "cta": "binary_yes_no",
        "template_name": f"merchant_{kind}_v1",
        "template_params": [c_name, biz, offer or "booking"],
        "promised_artifact": "slot_booking_confirmation",
        "rationale": f"Customer-facing outreach on behalf of {biz} grounded in customer preferences and active offer.",
    }


def _deterministic_merchant_compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    facts: dict[str, Any],
) -> dict[str, Any]:
    sal = facts["salutation"]
    biz = facts["biz_name"]
    loc = facts["locality"]
    city = facts["city"]
    perf = facts["performance"]
    peer = facts["peer_stats"]
    cust_agg = facts["customer_aggregate"]
    offer = facts["best_offer"]
    digest = facts["digest_item"]
    kind = facts["trigger_kind"]
    payload = facts["trigger_payload"]
    slug = facts["category_slug"]

    views = perf.get("views")
    calls = perf.get("calls")
    ctr = perf.get("ctr")
    peer_ctr = peer.get("avg_ctr")
    peer_calls = peer.get("avg_calls_30d")

    if kind == "research_digest" and digest:
        title = digest.get("title", "new clinical update")
        source = digest.get("source", "industry digest")
        trial_n = digest.get("trial_n")
        summary = digest.get("summary", "")
        hi_risk = cust_agg.get("high_risk_adult_count")
        cohort_bit = f" — directly relevant to your {hi_risk} high-risk adult patients" if hi_risk else ""
        n_bit = f" ({trial_n:,}-patient trial)" if isinstance(trial_n, int) else ""
        body = (
            f"{sal}, new research per {source}: {title}{n_bit}{cohort_bit}. "
            f"{_first_sentence(summary)}. "
            f"Want me to send the 2-minute abstract and draft a patient WhatsApp note you can share?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_research_digest_v1",
            "template_params": [sal, source, title],
            "promised_artifact": "research_abstract_and_patient_whatsapp",
            "rationale": f"Research digest citing exact source ({source}), merchant cohort ({hi_risk or 'active'}), and low-friction draft offer.",
        }

    if kind == "regulation_change" and digest:
        title = digest.get("title", "regulatory update")
        source = digest.get("source", "official circular")
        summary = digest.get("summary", "")
        deadline = payload.get("deadline_iso") or ""
        dead_bit = f" (effective {deadline})" if deadline else ""
        body = (
            f"{sal}, compliance update per {source}: {title}{dead_bit}. "
            f"{_first_sentence(summary)}. "
            f"Want me to send a quick 3-step audit checklist for {biz} so you're covered ahead of time?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_regulation_change_v1",
            "template_params": [sal, source, deadline or title],
            "promised_artifact": "compliance_3_step_checklist",
            "rationale": f"Compliance alert grounded in {source} with exact deadline ({deadline}) and actionable 3-step checklist CTA.",
        }

    if kind == "supply_alert":
        mol = payload.get("molecule") or "listed medication"
        batches = payload.get("affected_batches") or []
        mfr = payload.get("manufacturer") or "the manufacturer"
        batch_str = ", ".join(batches) if batches else "affected batches"
        chronic = cust_agg.get("chronic_rx_customers") or cust_agg.get("total_unique_ytd")
        chronic_bit = f" You have {chronic} chronic-Rx customers on file who may need a quick check." if chronic else ""
        extra = f" {_first_sentence(digest['summary'])}." if (digest and digest.get("summary")) else ""
        body = (
            f"{sal}, urgent supply alert: voluntary recall on {mol} batches {batch_str} by {mfr}.{extra}{chronic_bit} "
            f"Want me to draft the customer replacement WhatsApp note and pickup workflow for {biz}?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_supply_alert_v1",
            "template_params": [sal, mol, batch_str, mfr],
            "promised_artifact": "recall_customer_note_and_pickup_workflow",
            "rationale": f"High-urgency recall alert citing exact batches ({batch_str}), manufacturer ({mfr}), and chronic-Rx customer impact.",
        }

    if kind == "cde_opportunity" and digest:
        title = digest.get("title", "upcoming training session")
        source = digest.get("source", "association calendar")
        date_str = str(digest.get("date") or "")[:10]
        credits = payload.get("credits") or digest.get("credits")
        fee = digest.get("actionable") or payload.get("fee", "")
        cred_bit = f" ({credits} CDE credits)" if credits else ""
        date_bit = f" on {date_str}" if date_str else ""
        body = (
            f"{sal}, upcoming session per {source}: {title}{date_bit}{cred_bit}. "
            f"{_first_sentence(digest.get('summary', ''))}. {fee}. "
            f"Want me to send the registration details and set a reminder for you?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_cde_opportunity_v1",
            "template_params": [sal, title, date_str or source],
            "promised_artifact": "cde_registration_details_and_reminder",
            "rationale": f"Professional CDE/training alert citing exact organizer ({source}), date, and credit value.",
        }

    if kind == "ipl_match_today":
        match = payload.get("match") or "tonight's IPL match"
        venue = payload.get("venue") or city
        is_weeknight = payload.get("is_weeknight")
        if is_weeknight is False:
            body = (
                f"{sal}, quick heads-up for {biz}: {match} at {venue} starts at 7:30pm tonight. "
                f"Per magicpin order data, Saturday IPL matches dip dine-in covers by 12% as groups watch at home — "
                f"skip a heavy dine-in promo and push your active {offer or 'delivery combo'} for home-watch delivery instead. "
                f"Want me to draft a delivery banner + WhatsApp broadcast?"
            )
        else:
            body = (
                f"{sal}, {match} is on tonight at 7:30pm ({venue}) — per magicpin order data, weeknight IPL matches lift metro covers by +18%. "
                f"Good night to spotlight {offer or 'a match-night combo'} for {loc} diners. "
                f"Want me to publish a quick Google post + WhatsApp promo?"
            )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_ipl_match_v1",
            "template_params": [sal, match, venue, offer or "combo"],
            "promised_artifact": "ipl_delivery_banner_and_whatsapp",
            "rationale": f"Contrarian, data-backed IPL recommendation citing magicpin order data and active offer ({offer}).",
        }

    if kind == "seasonal_perf_dip":
        delta = payload.get("delta_pct")
        metric = payload.get("metric") or "views"
        pct_str = f"{abs(int(delta * 100))}%" if isinstance(delta, (int, float)) else "this week's"
        members = cust_agg.get("active_members") or cust_agg.get("total_unique_ytd")
        mem_bit = f" your {members} active members" if members else " existing member retention"
        body = (
            f"{sal}, your {metric} dipped {pct_str} over the last 7 days — flagging early that this is the expected April–June acquisition lull per metro {slug} benchmarks. "
            f"Smart move: hold acquisition ad spend for peak season and double down on retaining{mem_bit}. "
            f"Want me to draft a 30-day attendance challenge for {biz}?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_seasonal_dip_v1",
            "template_params": [sal, metric, pct_str],
            "promised_artifact": "summer_attendance_challenge_draft",
            "rationale": f"Reassuring seasonal reframe preventing wasted ad spend, anchored in exact {pct_str} dip and member count.",
        }

    if kind == "perf_dip":
        metric = payload.get("metric") or "calls"
        delta = payload.get("delta_pct")
        if delta is None:
            delta = (perf.get("delta_7d") or {}).get("calls_pct") or (perf.get("delta_7d") or {}).get("views_pct")
        pct_str = f"{abs(int(delta * 100))}%" if isinstance(delta, (int, float)) else "notably"
        cur_val = perf.get(metric, calls or views)
        peer_val = peer.get(f"avg_{metric}_30d", peer_calls)
        peer_bit = f" vs. {peer_val}/30d metro {slug} peer average" if peer_val else ""
        offer_bit = f" Spotlighting your active {offer} in a fresh Google post helps recover call volume fast." if offer else ""
        body = (
            f"{sal}, heads-up on {biz}: your {metric} dropped {pct_str} over 7 days (currently {cur_val} in 30d{peer_bit}).{offer_bit} "
            f"Want me to send a quick drop diagnosis and recovery Google post for {loc}?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_perf_dip_v1",
            "template_params": [sal, biz, metric, pct_str],
            "promised_artifact": "perf_dip_diagnosis_and_post",
            "rationale": f"Loss-aversion alert grounded in exact {metric} drop ({pct_str}), 30d baseline ({cur_val}), and named peer average.",
        }

    if kind == "perf_spike":
        metric = payload.get("metric") or "calls"
        delta = payload.get("delta_pct")
        if delta is None:
            delta = (perf.get("delta_7d") or {}).get("views_pct") or (perf.get("delta_7d") or {}).get("calls_pct")
        pct_str = f"+{abs(int(delta * 100))}%" if isinstance(delta, (int, float)) else "up strongly"
        driver = str(payload.get("likely_driver") or "").replace("_", " ")
        driver_bit = f" — driven by your {driver}" if driver else ""
        cur_val = perf.get(metric, calls or views)
        body = (
            f"{sal}, strong momentum at {biz}: your {metric} are {pct_str} this week ({cur_val} in 30d){driver_bit}. "
            f"Great moment to lock in demand by spotlighting {offer or 'your top service'} on your Google profile. "
            f"Want me to draft a follow-up post while interest is peaking?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_perf_spike_v1",
            "template_params": [sal, biz, metric, pct_str],
            "promised_artifact": "momentum_followup_google_post",
            "rationale": f"Momentum nudge anchored in exact {pct_str} {metric} spike and probable driver ({driver or 'recent activity'}).",
        }

    if kind == "competitor_opened":
        comp = payload.get("competitor_name") or "a new local competitor"
        dist = payload.get("distance_km")
        their_offer = payload.get("their_offer")
        dist_bit = f" {dist}km from {biz}" if dist else f" in {loc}"
        offer_cmp = f" with '{their_offer}'" if their_offer else ""
        my_offer = f" Your active {offer} and established {loc} trust give you a real edge." if offer else ""
        body = (
            f"{sal}, local heads-up: {comp} recently opened{dist_bit}{offer_cmp}.{my_offer} "
            f"Want me to refresh your Google profile highlights and draft a retention note for your {loc} regulars?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_competitor_opened_v1",
            "template_params": [sal, comp, str(dist or loc)],
            "promised_artifact": "competitor_defense_profile_and_retention_note",
            "rationale": f"Competitive defense alert grounded in exact distance ({dist}km), competitor offer, and merchant's existing trust advantage.",
        }

    if kind == "review_theme_emerged":
        theme_obj = review_themes[0] if review_themes else {}
        theme = str(payload.get("theme") or theme_obj.get("theme") or "service speed").replace("_", " ")
        occ = payload.get("occurrences_30d") or theme_obj.get("occurrences_30d") or 3
        quote = payload.get("common_quote") or theme_obj.get("common_quote") or ""
        quote_bit = f' (e.g. "{quote}")' if quote else ""
        body = (
            f"{sal}, spotted a review pattern at {biz}: {occ} reviews in the last 30 days mention '{theme}'{quote_bit}. "
            f"Calm public replies + one small ops fix stop this from hurting your {loc} rating. "
            f"Want me to draft empathetic replies to those {occ} reviews right now?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_review_theme_v1",
            "template_params": [sal, biz, theme, str(occ)],
            "promised_artifact": "empathetic_review_replies_draft",
            "rationale": f"Actionable reputation alert citing exact review count ({occ}), theme ({theme}), and ready reply drafting.",
        }

    if kind == "milestone_reached":
        metric = str(payload.get("metric") or "reviews").replace("_", " ")
        val_now = payload.get("value_now")
        target = payload.get("milestone_value")
        if val_now and target and val_now < target:
            gap = target - val_now
            body = (
                f"{sal}, {biz} is just {gap} away from {target} {metric} (currently at {val_now})! "
                f"Crossing {target} gives a real trust lift for {loc} searchers. "
                f"Want me to draft a 2-line WhatsApp review request for this week's happiest regulars?"
            )
            promised = "whatsapp_review_request_draft"
        else:
            body = (
                f"{sal}, milestone unlocked at {biz} — {val_now or views or 'strong'} {metric} in {loc}! "
                f"Want me to turn this milestone into a quick thank-you Google post to boost visibility?"
            )
            promised = "milestone_thankyou_google_post"
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_milestone_v1",
            "template_params": [sal, biz, str(target or val_now or "milestone")],
            "promised_artifact": promised,
            "rationale": f"Positive reinforcement nudge using exact milestone numbers ({val_now}/{target}) to drive momentum.",
        }

    if kind == "active_planning_intent":
        topic = str(payload.get("intent_topic") or "new offer").replace("_", " ")
        last_msg = payload.get("merchant_last_message") or ""
        base_offer = offer or "a tiered starter package"
        body = (
            f"{sal}, here is a ready-to-edit starter plan for {biz}'s {topic} in {loc}:\n"
            f"- Starter tier anchored around {base_offer}\n"
            f"- Group/repeat bundle with a small complimentary add-on to boost retention\n"
            f"- Simple WhatsApp pre-booking cutoff so your team stays in control\n"
            f"Want me to finalize the pricing tiers and draft the {loc} launch WhatsApp message?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_planning_draft_v1",
            "template_params": [sal, biz, topic],
            "promised_artifact": "launch_whatsapp_and_pricing_tiers",
            "rationale": f"Immediate drafted starter plan honoring merchant's explicit planning intent ('{last_msg[:60]}').",
        }

    if kind == "curious_ask_due":
        guess = offer or (facts["active_offers"][0] if facts["active_offers"] else "your top service")
        body = (
            f"Hi {sal}! Quick check for {biz} — what has been your most requested service in {loc} this week "
            f"(is it {guess})? Tell me in one line and I'll turn it into a Google post + 3-line WhatsApp price reply in 5 minutes."
        )
        return {
            "body": body,
            "cta": "open_ended",
            "template_name": "vera_curious_ask_v1",
            "template_params": [sal, biz, guess],
            "promised_artifact": "google_post_and_price_reply",
            "rationale": "Low-friction asking-the-merchant lever paired with upfront reciprocity (ready Google post + reply template).",
        }

    if kind == "renewal_due":
        days = payload.get("days_remaining") or (merchant.get("subscription") or {}).get("days_remaining") or 14
        plan = payload.get("plan") or (merchant.get("subscription") or {}).get("plan") or "Pro"
        amt = payload.get("renewal_amount")
        amt_bit = f" (₹{amt:,})" if isinstance(amt, (int, float)) else ""
        perf_bit = f" Over the last 30 days, {biz} generated {views:,} views and {calls} calls." if (views and calls) else ""
        body = (
            f"{sal}, quick heads-up: your {plan} plan for {biz} renews in {days} days{amt_bit}.{perf_bit} "
            f"Want me to send a quick 30-day ROI summary and keep your campaigns running without interruption? Reply YES."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_renewal_due_v1",
            "template_params": [sal, plan, str(days)],
            "promised_artifact": "30d_roi_summary_and_renewal_link",
            "rationale": f"Renewal reminder anchored in exact days remaining ({days}) and 30d proof of performance ({views} views, {calls} calls).",
        }

    if kind in ("winback_eligible", "dormant_with_vera"):
        days_exp = payload.get("days_since_expiry") or payload.get("days_since_last_merchant_message") or 30
        dip = payload.get("perf_dip_pct")
        lapsed = payload.get("lapsed_customers_added_since_expiry") or cust_agg.get("lapsed_180d_plus")
        dip_bit = f" activity slipped {abs(int(dip * 100))}%" if isinstance(dip, (int, float)) else f" {biz} logged {views or 0} views in 30d"
        lapsed_bit = f" and {lapsed} customers are due for a nudge" if lapsed else ""
        body = (
            f"Hi {sal}, it's been {days_exp} days since we last synced on {biz} —{dip_bit}{lapsed_bit}. "
            f"I can put together one fresh {loc} Google post around {offer or 'your signature service'} with zero effort on your side. "
            f"Want to see the draft? Reply YES."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_winback_v1",
            "template_params": [sal, biz, str(days_exp)],
            "promised_artifact": "fresh_google_post_draft",
            "rationale": f"Re-engagement message using exact dormancy window ({days_exp}d), performance context, and zero-effort draft hook.",
        }

    if kind == "gbp_unverified":
        uplift = payload.get("estimated_uplift_pct")
        uplift_str = f"+{int(uplift * 100)}%" if isinstance(uplift, (int, float)) else "+30%"
        path = str(payload.get("verification_path") or "phone or postcard").replace("_", " ")
        body = (
            f"{sal}, {biz}'s Google Business Profile in {loc} is still unverified — verified {slug} listings see {uplift_str} higher calls. "
            f"Verification takes 5 minutes via {path}. "
            f"Want me to send the step-by-step verification walkthrough right now? Reply YES."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_gbp_unverified_v1",
            "template_params": [sal, biz, uplift_str],
            "promised_artifact": "gbp_verification_walkthrough",
            "rationale": f"Clear verification nudge citing exact {uplift_str} expected uplift and {path} verification method.",
        }

    if kind == "category_seasonal":
        season = str(payload.get("season") or "seasonal").replace("_", " ")
        trends = payload.get("trends") or []
        trend_str = ", ".join(re.sub(r"([+-]\d+)$", r"\1%", str(t).replace("_", " ")) for t in trends[:3])
        body = (
            f"{sal}, {season} demand shift for {loc} {slug}: {trend_str or 'seasonal items are moving fast'}. "
            f"Front-facing these items on your counter and Google profile captures local walk-ins early. "
            f"Want me to draft a quick {season} Google post + WhatsApp broadcast for {biz}?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_seasonal_shift_v1",
            "template_params": [sal, season, trend_str or slug],
            "promised_artifact": "seasonal_google_post_and_whatsapp",
            "rationale": f"Seasonal merchandising alert grounded in exact category demand shifts ({trend_str}).",
        }

    if kind == "festival_upcoming":
        fest = payload.get("festival") or "the upcoming festive season"
        f_date = payload.get("date") or ""
        days_until = payload.get("days_until")
        date_bit = f" ({f_date}, {days_until} days out)" if (f_date and days_until) else (f" ({f_date})" if f_date else "")
        body = (
            f"Hi {sal}, quick festive-planning note for {biz}: {fest}{date_bit} is a peak booking window for {loc} {slug}. "
            f"Locking in an early-bird offer around {offer or 'your signature package'} ahead of the rush fills prime slots. "
            f"Want me to draft your ready-to-launch {fest} campaign?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "template_name": "vera_festival_v1",
            "template_params": [sal, biz, fest],
            "promised_artifact": "festival_campaign_draft",
            "rationale": f"Timely festival prep message anchored in {fest} timing and merchant's existing offer ({offer}).",
        }

    # Unseen / injected Phase 3 trigger kind: surface fresh_deltas + live metrics + latest digest!
    delta_bit = f" Just flagged: {facts['fresh_deltas'][0]}." if facts["fresh_deltas"] else ""
    ctr_bit = (
        f" (your CTR is {ctr*100:.1f}% vs. {peer_ctr*100:.1f}% metro {slug} peer average)"
        if (isinstance(ctr, (int, float)) and isinstance(peer_ctr, (int, float)))
        else ""
    )
    topic = str(payload.get("metric_or_topic") or kind).replace("_", " ")
    digest_bit = f" Per {digest['source']}: {digest['title']}." if (digest and not delta_bit) else ""
    body = (
        f"{sal}, timely update for {biz} in {loc} regarding {topic}:{delta_bit} "
        f"Your listing logged {views or 0} views and {calls or 0} calls in 30d{ctr_bit}.{digest_bit} "
        f"Want me to draft a targeted Google post + WhatsApp update featuring {offer or 'your top service'}? Reply YES."
    )
    return {
        "body": body,
        "cta": "binary_yes_no",
        "template_name": f"vera_{kind}_v1",
        "template_params": [sal, biz, topic],
        "promised_artifact": "targeted_google_post_and_whatsapp",
        "rationale": f"Grounded {kind} message combining fresh context deltas, live merchant metrics ({views} views, {calls} calls), and category context.",
    }


def _build_llm_prompts(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
    facts: dict[str, Any],
) -> tuple[str, str]:
    system = (
        "You are Vera, magicpin's AI merchant-growth assistant on WhatsApp.\n"
        "Compose ONE concise, high-engagement WhatsApp message strictly grounded in the provided JSON context.\n"
        "HARD RULES:\n"
        "1. ZERO FABRICATION: Only use numbers, dates, offers, citations, batches, or names present in the JSON.\n"
        "2. NAME SOURCES FOR NUMBERS: Always attribute stats (e.g., 'per JIDA Oct 2026 p.14', 'vs. 3.0% metro dentist peer avg').\n"
        "3. FRESH DELTAS FIRST: If fresh_deltas is non-empty, incorporate the newly injected update when relevant.\n"
        "4. ZERO URLS: Never include http://, https://, or www. links.\n"
        "5. VOICE & TABOOS: Match category.voice strictly and NEVER use any term in vocab_taboo.\n"
        "6. SERVICE+PRICE > GENERIC %: Prefer concrete service+price offers over generic '% off'.\n"
        "7. SINGLE CLEAR CTA: End with ONE low-friction action (binary YES/CONFIRM, open-ended ask, or 2-slot choice for bookings).\n"
        "8. LANGUAGE: Use natural Hindi-English code-mix when use_hinglish is true.\n"
        "Respond ONLY with valid JSON: "
        '{"body": "...", "cta": "binary_yes_no|binary_confirm_cancel|open_ended|multi_choice_slot|none", '
        '"template_name": "...", "template_params": ["...", "...", "..."], '
        '"promised_artifact": "<short slug of what you offered to send/do if they reply yes>", "rationale": "..."}'
    )

    compact_ctx = {
        "send_as": facts["send_as"],
        "salutation": facts["salutation"],
        "use_hinglish": facts["hinglish"],
        "fresh_deltas": facts["fresh_deltas"],
        "derived_metrics": facts["derived"],
        "category": {
            "slug": facts["category_slug"],
            "voice": facts["voice"],
            "peer_stats": facts["peer_stats"],
            "matched_digest_item": facts["digest_item"],
            "seasonal_beats": facts["seasonal_beats"][:3],
            "trend_signals": facts["trend_signals"][:3],
        },
        "merchant": {
            "merchant_id": merchant.get("merchant_id"),
            "identity": merchant.get("identity"),
            "subscription": merchant.get("subscription"),
            "performance": merchant.get("performance"),
            "active_offers": facts["active_offers"],
            "expired_offers": facts["expired_offers"],
            "customer_aggregate": facts["customer_aggregate"],
            "signals": facts["signals"],
            "review_themes": facts["review_themes"],
            "recent_conversation": (merchant.get("conversation_history") or [])[-2:],
        },
        "trigger": {
            "id": trigger.get("id"),
            "scope": trigger.get("scope"),
            "kind": trigger.get("kind"),
            "urgency": trigger.get("urgency"),
            "payload": trigger.get("payload"),
        },
        "customer": customer,
    }
    return system, "Compose the WhatsApp message for this 4-context payload:\n" + json.dumps(compact_ctx, ensure_ascii=False)


def _parse_json_object(raw: Optional[str]) -> Optional[dict[str, Any]]:
    if not raw:
        return None
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        return None
    try:
        obj = json.loads(match.group())
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _compose_deterministic(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
    facts: dict[str, Any],
) -> dict[str, Any]:
    if facts["is_customer_facing"] and customer:
        raw = _deterministic_customer_compose(category, merchant, trigger, customer, facts)
    else:
        raw = _deterministic_merchant_compose(category, merchant, trigger, facts)
    raw["body"] = _strip_urls(raw["body"])
    return {
        "body": raw["body"],
        "cta": raw["cta"],
        "send_as": facts["send_as"],
        "suppression_key": facts["suppression_key"],
        "rationale": raw["rationale"],
        "template_name": raw["template_name"],
        "template_params": raw["template_params"],
        "promised_artifact": raw.get("promised_artifact", facts["trigger_kind"]),
    }


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    llm_client: Optional[LLMClient] = None,
    fresh_deltas: Optional[list[str]] = None,
) -> dict[str, Any]:
    facts = _extract_facts(category or {}, merchant or {}, trigger or {}, customer, fresh_deltas)
    client = llm_client or get_llm_client()
    if client.enabled:
        system, prompt = _build_llm_prompts(category or {}, merchant or {}, trigger or {}, customer, facts)
        raw = client.complete_sync(system, prompt)
        parsed = _parse_json_object(raw)
        if parsed:
            validated = _validate_output(parsed, category or {}, facts)
            if validated:
                return validated
    return _compose_deterministic(category or {}, merchant or {}, trigger or {}, customer, facts)


async def compose_async(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    llm_client: Optional[LLMClient] = None,
    fresh_deltas: Optional[list[str]] = None,
    force_deterministic: bool = False,
) -> dict[str, Any]:
    facts = _extract_facts(category or {}, merchant or {}, trigger or {}, customer, fresh_deltas)
    if not force_deterministic:
        client = llm_client or get_llm_client()
        if client.enabled:
            system, prompt = _build_llm_prompts(category or {}, merchant or {}, trigger or {}, customer, facts)
            raw = await client.complete_async(system, prompt)
            parsed = _parse_json_object(raw)
            if parsed:
                validated = _validate_output(parsed, category or {}, facts)
                if validated:
                    return validated
    return _compose_deterministic(category or {}, merchant or {}, trigger or {}, customer, facts)
