"""Append-only log of every billable event -> results/costs.csv.

Rates (verified 2026-11-09, see NOTES.md):
  L4 dedicated replica (Baseten):   $0.01417 / min  ($0.85 / h; 54 min billed $0.76 on 2026-10-29)
  GLM-5.3-Flash Model API (Baseten): $0.15 / 1M input, $0.03 / 1M cached input, $0.50 / 1M output
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COSTS_CSV = ROOT / "results" / "costs.csv"
FIELDS = ["timestamp_utc", "service", "item", "quantity", "unit", "rate_usd_per_unit", "usd", "note"]

L4_USD_PER_MIN = 0.85 / 60
GLM_RATES = {"input": 0.15e-6, "cached_input": 0.03e-6, "output": 0.50e-6}


def log_cost(service: str, item: str, quantity: float, unit: str, rate: float, note: str = "") -> float:
    COSTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not COSTS_CSV.exists()
    usd = quantity * rate
    with COSTS_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "service": service, "item": item, "quantity": f"{quantity:.6g}", "unit": unit,
            "rate_usd_per_unit": f"{rate:.3g}", "usd": f"{usd:.6f}", "note": note,
        })
    return usd


def log_glm_usage(usage: dict, note: str = "") -> float:
    """Log one chat-completion `usage` object. Cached tokens are a subset of prompt_tokens."""
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    uncached = usage["prompt_tokens"] - cached
    out = usage["completion_tokens"]
    total = 0.0
    total += log_cost("glm", "input_tokens", uncached, "token", GLM_RATES["input"], note)
    if cached:
        total += log_cost("glm", "cached_input_tokens", cached, "token", GLM_RATES["cached_input"], note)
    total += log_cost("glm", "output_tokens", out, "token", GLM_RATES["output"], note)
    return total


def log_l4_minutes(minutes: float, item: str, note: str = "") -> float:
    return log_cost("tribe_l4", item, minutes, "minute", L4_USD_PER_MIN, note)


def totals() -> dict:
    t = {"glm": 0.0, "tribe_l4": 0.0}
    if COSTS_CSV.exists():
        for row in csv.DictReader(COSTS_CSV.open()):
            t[row["service"]] = t.get(row["service"], 0.0) + float(row["usd"])
    return t


def baseten_api_key() -> str:
    """BASETEN_API_KEY env var, else the key the Baseten CLI stored (never printed)."""
    k = os.environ.get("BASETEN_API_KEY")
    if k:
        return k
    p = Path.home() / "Library" / "Application Support" / "baseten" / "auth.json"
    if not p.exists():
        p = Path.home() / ".config" / "baseten" / "auth.json"
    auth = json.loads(p.read_text())
    return auth["profiles"][auth["current"]]["api_key"]


if __name__ == "__main__":
    print(json.dumps(totals(), indent=1))
