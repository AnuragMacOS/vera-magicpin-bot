#!/usr/bin/env python3
"""Comprehensive v2 verification + chaos test suite for Vera Merchant AI Engine."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from bot import app, compose, store
from vera_bot.composer import _has_ungrounded_numbers
from vera_bot.store import StateStore


URL_RE = re.compile(r"(https?://|www\.)", re.IGNORECASE)
QUALIFYING = ("would you", "do you", "can you tell", "what if", "how about")
ACTIONING = ("done", "sending", "draft", "here", "confirm", "proceed", "next")


def run_tests(expanded_dir: Path) -> None:
    client = TestClient(app)
    assert client.post("/v1/teardown").status_code == 200

    # 1. Healthz & Metadata
    hz = client.get("/v1/healthz").json()
    assert hz["status"] == "ok" and hz["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    meta = client.get("/v1/metadata").json()
    assert meta["version"] == "2.0.0"
    print(f"[PASS] healthz + metadata (model={meta['model']})")

    # 2. Context validation, idempotency, and Phase 3 version-diffing
    assert client.post("/v1/context", json={"scope": "invalid", "context_id": "x", "version": 1, "payload": {}}).status_code == 400
    cats = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (expanded_dir / "categories").glob("*.json")}
    for cat in cats.values():
        assert client.post("/v1/context", json={"scope": "category", "context_id": cat["slug"], "version": 1, "payload": cat}).status_code == 200
    assert client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cats["dentists"]}).status_code == 409

    # Phase 3 version bump: inject new compliance digest item and verify version-diff catches it!
    dentists_v2 = json.loads(json.dumps(cats["dentists"]))
    dentists_v2["digest"].append(
        {
            "id": "d_2026W18_autoclave_rule",
            "kind": "compliance",
            "title": "DCI daily autoclave spore log mandatory from 2026-06-01",
            "source": "DCI Circular 88/2026",
            "summary": "All solo clinics must retain weekly spore test strips.",
        }
    )
    assert client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 2, "payload": dentists_v2}).status_code == 200
    deltas = store.get_fresh_deltas("dentists", None)
    assert any("DCI Circular 88/2026" in d for d in deltas), f"Version diff missed new digest: {deltas}"
    print("[PASS] Version-diff detected newly injected Phase 3 digest item")

    # 3. Full warmup load (50 merchants, 200 customers)
    for p in (expanded_dir / "merchants").glob("*.json"):
        m = json.loads(p.read_text(encoding="utf-8"))
        assert client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m}).status_code == 200
    for p in (expanded_dir / "customers").glob("*.json"):
        c = json.loads(p.read_text(encoding="utf-8"))
        assert client.post("/v1/context", json={"scope": "customer", "context_id": c["customer_id"], "version": 1, "payload": c}).status_code == 200
    assert client.get("/v1/healthz").json()["contexts_loaded"] == {"category": 5, "merchant": 50, "customer": 200, "trigger": 0}
    print("[PASS] Warmup counts exact: 5 categories, 50 merchants, 200 customers")

    # 4. SQLite WAL restart recovery check
    reloaded = StateStore(db_path=store.db_path)
    assert reloaded.counts() == {"category": 5, "merchant": 50, "customer": 200, "trigger": 0}
    print("[PASS] SQLite WAL crash/restart recovery verified")

    # 5. Tick test on all 30 canonical pairs + Turn-1 promised artifact fulfillment
    pairs = json.loads((expanded_dir / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]
    tids = []
    for pair in pairs:
        tid = pair["trigger_id"]
        t = json.loads((expanded_dir / "triggers" / f"{tid}.json").read_text(encoding="utf-8"))
        assert client.post("/v1/context", json={"scope": "trigger", "context_id": tid, "version": 1, "payload": t}).status_code == 200
        tids.append(tid)

    compliance_conv_id = None
    total_actions = 0
    for i in range(0, len(tids), 5):
        resp = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": tids[i : i + 5]}).json()
        for a in resp["actions"]:
            assert len(a["body"]) >= 25 and not URL_RE.search(a["body"])
            if a["trigger_id"] == "trg_002_compliance_dci_radiograph":
                compliance_conv_id = a["conversation_id"]
            total_actions += 1
    assert total_actions >= 28
    assert client.post("/v1/tick", json={"now": "2026-04-26T10:40:00Z", "available_triggers": tids[:5]}).json()["actions"] == []
    print(f"[PASS] POST /v1/tick composed {total_actions} actions + deduped repeat batch")

    # Verify Turn-1 promised artifact (compliance checklist) is actually delivered when merchant says YES!
    assert compliance_conv_id is not None
    art_reply = client.post(
        "/v1/reply",
        json={
            "conversation_id": compliance_conv_id,
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": "Yes please send it",
            "turn_number": 2,
        },
    ).json()
    assert art_reply["action"] == "send" and "checklist" in art_reply["body"].lower()
    print("[PASS] Turn-1 promised artifact (3-step compliance checklist) delivered accurately on YES")

    # 6. Replay scenarios: Auto-reply hell, Intent transition, Hostile, GST curveball
    seq = []
    for i in range(1, 5):
        r = client.post(
            "/v1/reply",
            json={
                "conversation_id": f"conv_auto_{i}",
                "merchant_id": "m_001_drmeera_dentist_delhi",
                "from_role": "merchant",
                "message": "Thank you for contacting us! Our team will respond shortly.",
                "turn_number": i + 1,
            },
        ).json()
        seq.append(r["action"])
        if r["action"] == "end":
            break
    assert seq == ["wait", "wait", "end"], seq

    ir = client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_intent_1",
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": "Ok lets do it. Whats next?",
            "turn_number": 2,
        },
    ).json()
    assert ir["action"] == "send" and any(w in ir["body"].lower() for w in ACTIONING) and not any(w in ir["body"].lower() for w in QUALIFYING)

    hr = client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_hostile",
            "merchant_id": "m_002_bharat_dentist_mumbai",
            "from_role": "merchant",
            "message": "Stop messaging me. This is useless spam.",
            "turn_number": 2,
        },
    ).json()
    assert hr["action"] == "end"

    ot = client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_gst",
            "merchant_id": "m_003_studio11_salon_hyderabad",
            "from_role": "merchant",
            "message": "Can you also help me with my GST filing?",
            "turn_number": 2,
        },
    ).json()
    assert ot["action"] == "send" and not URL_RE.search(ot["body"])
    print("[PASS] All 4 replay scenarios (auto-reply, intent, hostile, GST curveball)")

    # 7. Chaos / Fuzz tests (brand-new unseen trigger kind + sparse merchant + numeric grounding verifier)
    unseen_trg = {
        "id": "trg_chaos_monsoon_001",
        "scope": "merchant",
        "kind": "monsoon_flood_alert",
        "source": "external",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "customer_id": None,
        "payload": {"metric_or_topic": "heavy_rain_reschedule_wave"},
        "urgency": 4,
        "suppression_key": "chaos:monsoon:m_001",
    }
    assert client.post("/v1/context", json={"scope": "trigger", "context_id": unseen_trg["id"], "version": 1, "payload": unseen_trg}).status_code == 200
    chaos_resp = client.post("/v1/tick", json={"now": "2026-04-26T11:00:00Z", "available_triggers": [unseen_trg["id"]]}).json()
    assert len(chaos_resp["actions"]) == 1
    assert "DCI Circular 88/2026" in chaos_resp["actions"][0]["body"]
    # Numeric grounding gate check: fabricated number 99999 must be caught!
    assert _has_ungrounded_numbers("Get 99999 views today!", {"2410", "18"}) == "99999"
    assert _has_ungrounded_numbers("Your 2,410 views and 18 calls", {"2410", "18"}) is None
    print("[PASS] Chaos tests (unseen trigger + Phase 3 delta surfacing + numeric hallucination gate)")

    # 8. Clean teardown
    assert client.post("/v1/teardown").status_code == 200
    assert client.get("/v1/healthz").json()["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    print("\nALL V2 TESTS PASSED!")


if __name__ == "__main__":
    exp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../challenge/expanded")
    run_tests(exp)
