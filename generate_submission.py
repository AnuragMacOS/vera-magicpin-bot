#!/usr/bin/env python3
"""Generate submission.jsonl for the 30 canonical test pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bot import compose


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate submission.jsonl from expanded dataset.")
    parser.add_argument("--expanded-dir", default="expanded", help="Path to expanded dataset directory")
    parser.add_argument("--out", default="submission.jsonl", help="Output JSONL path")
    args = parser.parse_args()

    exp = Path(args.expanded_dir)
    pairs = json.loads((exp / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]

    categories = {
        json.loads(p.read_text(encoding="utf-8")).get("slug", p.stem): json.loads(p.read_text(encoding="utf-8"))
        for p in (exp / "categories").glob("*.json")
    }
    merchants = {
        json.loads(p.read_text(encoding="utf-8"))["merchant_id"]: json.loads(p.read_text(encoding="utf-8"))
        for p in (exp / "merchants").glob("*.json")
    }
    customers = {
        json.loads(p.read_text(encoding="utf-8"))["customer_id"]: json.loads(p.read_text(encoding="utf-8"))
        for p in (exp / "customers").glob("*.json")
    }
    triggers = {
        json.loads(p.read_text(encoding="utf-8"))["id"]: json.loads(p.read_text(encoding="utf-8"))
        for p in (exp / "triggers").glob("*.json")
    }

    lines = []
    for pair in pairs:
        merchant = merchants[pair["merchant_id"]]
        category = categories[merchant["category_slug"]]
        trigger = triggers[pair["trigger_id"]]
        customer = customers.get(pair.get("customer_id")) if pair.get("customer_id") else None
        res = compose(category, merchant, trigger, customer)
        lines.append(json.dumps({"test_id": pair["test_id"], **res}, ensure_ascii=False))

    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} canonical compositions to {args.out}")


if __name__ == "__main__":
    main()
