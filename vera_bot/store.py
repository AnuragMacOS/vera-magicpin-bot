"""Thread-safe state store with Version-Diff detection, SHA-256 LRU cache, and SQLite WAL persistence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Optional


VALID_SCOPES = frozenset({"category", "merchant", "customer", "trigger"})


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (text or "").lower())).strip()


def compute_context_diff(scope: str, old_payload: Optional[dict[str, Any]], new_payload: dict[str, Any]) -> list[str]:
    """Compute human-readable Phase 3 deltas when a context version bumps."""
    if not old_payload:
        return []
    deltas: list[str] = []

    if scope == "category":
        old_ids = {d.get("id") for d in (old_payload.get("digest") or []) if isinstance(d, dict)}
        for d in new_payload.get("digest") or []:
            if isinstance(d, dict) and d.get("id") not in old_ids:
                src = d.get("source") or "new digest"
                deltas.append(f"NEW DIGEST ({src}): {d.get('title', '')} — {d.get('summary', '')}")
        old_trends = {t.get("query") for t in (old_payload.get("trend_signals") or []) if isinstance(t, dict)}
        for t in new_payload.get("trend_signals") or []:
            if isinstance(t, dict) and t.get("query") not in old_trends:
                deltas.append(f"NEW TREND: {t.get('query')} ({t.get('delta_yoy')})")

    elif scope == "merchant":
        old_perf = old_payload.get("performance") or {}
        new_perf = new_payload.get("performance") or {}
        for k in ("views", "calls", "directions", "ctr", "leads"):
            ov, nv = old_perf.get(k), new_perf.get(k)
            if ov is not None and nv is not None and ov != nv:
                deltas.append(f"UPDATED {k}: {ov} -> {nv}")
        old_sigs = set(old_payload.get("signals") or [])
        for s in new_payload.get("signals") or []:
            if s not in old_sigs:
                deltas.append(f"NEW SIGNAL: {s}")
        old_offers = {o.get("id") for o in (old_payload.get("offers") or []) if isinstance(o, dict)}
        for o in new_payload.get("offers") or []:
            if isinstance(o, dict) and o.get("id") not in old_offers:
                deltas.append(f"NEW OFFER: {o.get('title')} ({o.get('status')})")

    return deltas


class StateStore:
    """In-memory O(1) store backed by lightweight SQLite WAL for crash/restart recovery."""

    def __init__(self, db_path: Optional[str] = None, max_cache_size: int = 1000) -> None:
        self._lock = threading.RLock()
        self.started_at: float = time.time()
        self.db_path = db_path if db_path is not None else os.getenv("STATE_DB_PATH", "vera_state.db")
        self.max_cache_size = max_cache_size

        # (scope, context_id) -> {"version": int, "payload": dict, "deltas": list[str], ...}
        self.contexts: dict[tuple[str, str], dict[str, Any]] = {}
        self.conversations: dict[str, dict[str, Any]] = {}
        self.suppressed_keys: set[str] = set()
        self.suppressed_merchants: set[str] = set()
        self.merchant_msg_counts: dict[str, dict[str, int]] = {}
        self._compose_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._conv_seq: int = 0

        self._conn: Optional[sqlite3.Connection] = None
        if self.db_path:
            self._init_db()
            self._load_from_db()

    def _init_db(self) -> None:
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS contexts (
                scope TEXT NOT NULL,
                context_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                deltas_json TEXT NOT NULL,
                delivered_at TEXT NOT NULL,
                stored_at TEXT NOT NULL,
                PRIMARY KEY (scope, context_id)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                state_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS suppressions (
                kind TEXT NOT NULL,
                token TEXT NOT NULL,
                PRIMARY KEY (kind, token)
            )
            """
        )
        self._conn.commit()

    def _load_from_db(self) -> None:
        if not self._conn:
            return
        cur = self._conn.cursor()
        for scope, cid, ver, pjson, djson, deliv, stored in cur.execute(
            "SELECT scope, context_id, version, payload_json, deltas_json, delivered_at, stored_at FROM contexts"
        ):
            self.contexts[(scope, cid)] = {
                "version": ver,
                "payload": json.loads(pjson),
                "deltas": json.loads(djson),
                "delivered_at": deliv,
                "stored_at": stored,
            }
        for cid, sjson in cur.execute("SELECT conversation_id, state_json FROM conversations"):
            self.conversations[cid] = json.loads(sjson)
        self._conv_seq = len(self.conversations)
        for kind, tok in cur.execute("SELECT kind, token FROM suppressions"):
            if kind == "key":
                self.suppressed_keys.add(tok)
            elif kind == "merchant":
                self.suppressed_merchants.add(tok)

    def _persist_context(self, scope: str, cid: str, entry: dict[str, Any]) -> None:
        if not self._conn:
            return
        self._conn.execute(
            """
            INSERT OR REPLACE INTO contexts
            (scope, context_id, version, payload_json, deltas_json, delivered_at, stored_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scope,
                cid,
                entry["version"],
                json.dumps(entry["payload"], ensure_ascii=False),
                json.dumps(entry["deltas"], ensure_ascii=False),
                entry["delivered_at"],
                entry["stored_at"],
            ),
        )
        self._conn.commit()

    def _persist_conversation(self, cid: str, conv: dict[str, Any]) -> None:
        if not self._conn:
            return
        self._conn.execute(
            "INSERT OR REPLACE INTO conversations (conversation_id, state_json) VALUES (?, ?)",
            (cid, json.dumps(conv, ensure_ascii=False)),
        )
        self._conn.commit()

    def _persist_suppression(self, kind: str, token: str) -> None:
        if not self._conn:
            return
        self._conn.execute(
            "INSERT OR IGNORE INTO suppressions (kind, token) VALUES (?, ?)",
            (kind, token),
        )
        self._conn.commit()

    def uptime_seconds(self) -> int:
        return int(time.time() - self.started_at)

    def counts(self) -> dict[str, int]:
        with self._lock:
            out = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
            for scope, _ in self.contexts:
                if scope in out:
                    out[scope] += 1
            return out

    def upsert_context(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: dict[str, Any],
        delivered_at: str,
    ) -> tuple[bool, dict[str, Any]]:
        if scope not in VALID_SCOPES:
            return False, {
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"Scope must be one of {sorted(VALID_SCOPES)}, got '{scope}'",
            }
        with self._lock:
            key = (scope, context_id)
            existing = self.contexts.get(key)
            if existing is not None and existing["version"] >= version:
                return False, {
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": existing["version"],
                }
            deltas = compute_context_diff(scope, existing["payload"] if existing else None, payload)
            stored_at = utc_now_iso()
            entry = {
                "version": version,
                "payload": payload,
                "deltas": deltas,
                "delivered_at": delivered_at,
                "stored_at": stored_at,
            }
            self.contexts[key] = entry
            self._persist_context(scope, context_id, entry)
            return True, {
                "accepted": True,
                "ack_id": f"ack_{context_id}_v{version}",
                "stored_at": stored_at,
            }

    def get_context_entry(self, scope: str, context_id: Optional[str]) -> Optional[dict[str, Any]]:
        if not context_id:
            return None
        with self._lock:
            return self.contexts.get((scope, context_id))

    def get_context(self, scope: str, context_id: Optional[str]) -> Optional[dict[str, Any]]:
        entry = self.get_context_entry(scope, context_id)
        return entry["payload"] if entry else None

    def get_fresh_deltas(
        self,
        category_slug: Optional[str],
        merchant_id: Optional[str],
    ) -> list[str]:
        deltas: list[str] = []
        cat_e = self.get_context_entry("category", category_slug)
        if cat_e and cat_e.get("deltas"):
            deltas.extend(cat_e["deltas"])
        m_e = self.get_context_entry("merchant", merchant_id)
        if m_e and m_e.get("deltas"):
            deltas.extend(m_e["deltas"])
        return deltas

    def cache_key(
        self,
        category_slug: str,
        merchant_id: str,
        trigger_id: str,
        customer_id: Optional[str],
    ) -> str:
        cv = (self.get_context_entry("category", category_slug) or {}).get("version", 0)
        mv = (self.get_context_entry("merchant", merchant_id) or {}).get("version", 0)
        tv = (self.get_context_entry("trigger", trigger_id) or {}).get("version", 0)
        cuv = (self.get_context_entry("customer", customer_id) or {}).get("version", 0) if customer_id else 0
        raw = f"{category_slug}:{cv}|{merchant_id}:{mv}|{trigger_id}:{tv}|{customer_id or ''}:{cuv}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_cached_composition(self, key: str) -> Optional[dict[str, Any]]:
        with self._lock:
            val = self._compose_cache.get(key)
            if val is not None:
                self._compose_cache.move_to_end(key)
                return dict(val)
            return None

    def set_cached_composition(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._compose_cache[key] = dict(value)
            self._compose_cache.move_to_end(key)
            while len(self._compose_cache) > self.max_cache_size:
                self._compose_cache.popitem(last=False)

    def next_conversation_id(self, merchant_id: str, trigger_kind: str, customer_id: Optional[str] = None) -> str:
        with self._lock:
            self._conv_seq += 1
            m_short = "_".join(merchant_id.split("_")[:2]) if "_" in merchant_id else merchant_id[:12]
            if customer_id:
                c_short = "_".join(customer_id.split("_")[:2]) if "_" in customer_id else customer_id[:12]
                return f"conv_{c_short}_{trigger_kind}_{self._conv_seq:03d}"
            return f"conv_{m_short}_{trigger_kind}_{self._conv_seq:03d}"

    def suppression_token(self, suppression_key: str, merchant_id: str, customer_id: Optional[str] = None) -> str:
        return f"{suppression_key}|{merchant_id}|{customer_id or ''}"

    def is_suppressed(self, suppression_key: str, merchant_id: str, customer_id: Optional[str] = None) -> bool:
        with self._lock:
            if merchant_id in self.suppressed_merchants:
                return True
            if suppression_key:
                tok = self.suppression_token(suppression_key, merchant_id, customer_id)
                if tok in self.suppressed_keys:
                    return True
            return False

    def mark_suppressed(self, suppression_key: str, merchant_id: str, customer_id: Optional[str] = None) -> None:
        with self._lock:
            if suppression_key:
                tok = self.suppression_token(suppression_key, merchant_id, customer_id)
                self.suppressed_keys.add(tok)
                self._persist_suppression("key", tok)

    def suppress_merchant(self, merchant_id: Optional[str]) -> None:
        if not merchant_id:
            return
        with self._lock:
            self.suppressed_merchants.add(merchant_id)
            self._persist_suppression("merchant", merchant_id)

    def start_conversation(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: Optional[str],
        trigger_id: str,
        trigger_kind: str,
        send_as: str,
        body: str,
        cta: str,
        suppression_key: str,
        rationale: str,
        promised_artifact: str = "",
    ) -> None:
        with self._lock:
            conv = {
                "conversation_id": conversation_id,
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "trigger_id": trigger_id,
                "trigger_kind": trigger_kind,
                "send_as": send_as,
                "suppression_key": suppression_key,
                "promised_artifact": promised_artifact,
                "fsm_state": "OFFERED_ARTIFACT" if promised_artifact else "INITIATED",
                "auto_reply_count": 0,
                "sent_bodies": [body],
                "turns": [
                    {
                        "from": send_as,
                        "message": body,
                        "cta": cta,
                        "rationale": rationale,
                        "turn_number": 1,
                    }
                ],
            }
            self.conversations[conversation_id] = conv
            self._persist_conversation(conversation_id, conv)
            self.mark_suppressed(suppression_key, merchant_id, customer_id)

    def get_or_create_conversation(
        self,
        conversation_id: str,
        merchant_id: Optional[str],
        customer_id: Optional[str],
    ) -> dict[str, Any]:
        with self._lock:
            conv = self.conversations.get(conversation_id)
            if conv is None:
                conv = {
                    "conversation_id": conversation_id,
                    "merchant_id": merchant_id,
                    "customer_id": customer_id,
                    "trigger_id": None,
                    "trigger_kind": "",
                    "send_as": "merchant_on_behalf" if customer_id else "vera",
                    "suppression_key": "",
                    "promised_artifact": "",
                    "fsm_state": "INITIATED",
                    "auto_reply_count": 0,
                    "sent_bodies": [],
                    "turns": [],
                }
                self.conversations[conversation_id] = conv
            else:
                if merchant_id and not conv.get("merchant_id"):
                    conv["merchant_id"] = merchant_id
                if customer_id and not conv.get("customer_id"):
                    conv["customer_id"] = customer_id
            return conv

    def record_incoming_turn(
        self,
        conversation_id: str,
        merchant_id: Optional[str],
        customer_id: Optional[str],
        from_role: str,
        message: str,
        turn_number: int,
    ) -> tuple[dict[str, Any], int]:
        with self._lock:
            conv = self.get_or_create_conversation(conversation_id, merchant_id, customer_id)
            conv["turns"].append({"from": from_role, "message": message, "turn_number": turn_number})
            norm = normalize_text(message)
            msg_hash = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
            m_key = merchant_id or conv.get("merchant_id") or conversation_id
            m_counts = self.merchant_msg_counts.setdefault(m_key, {})
            m_counts[msg_hash] = m_counts.get(msg_hash, 0) + 1
            self._persist_conversation(conversation_id, conv)
            return conv, m_counts[msg_hash]

    def record_outgoing_turn(
        self,
        conversation_id: str,
        action: str,
        body: Optional[str] = None,
        cta: Optional[str] = None,
        rationale: str = "",
        fsm_state: Optional[str] = None,
    ) -> None:
        with self._lock:
            conv = self.conversations.get(conversation_id)
            if not conv:
                return
            if fsm_state:
                conv["fsm_state"] = fsm_state
            elif action == "end":
                conv["fsm_state"] = "ENDED"
            elif action == "wait":
                conv["fsm_state"] = "WAITING"
            if body:
                conv["sent_bodies"].append(body)
            conv["turns"].append(
                {
                    "from": conv.get("send_as", "vera"),
                    "action": action,
                    "message": body or "",
                    "cta": cta or "none",
                    "rationale": rationale,
                }
            )
            self._persist_conversation(conversation_id, conv)

    def clear(self) -> None:
        with self._lock:
            self.contexts.clear()
            self.conversations.clear()
            self.suppressed_keys.clear()
            self.suppressed_merchants.clear()
            self.merchant_msg_counts.clear()
            self._compose_cache.clear()
            self._conv_seq = 0
            if self._conn:
                self._conn.execute("DELETE FROM contexts")
                self._conn.execute("DELETE FROM conversations")
                self._conn.execute("DELETE FROM suppressions")
                self._conn.commit()
