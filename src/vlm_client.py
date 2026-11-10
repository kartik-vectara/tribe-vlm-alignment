"""GLM-5.3-Flash (Baseten Model APIs) client: disk cache, pacing, retries, JSON validation, cost log.

Every call is cached under results/vlm/cache/<sha256(model, messages, params)>.json, so a re-run
costs $0. Usage (tokens, dollars, latency) of every *paid* call goes to results/vlm/usage.csv and
results/costs.csv.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import jsonschema
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.costs import GLM_RATES, baseten_api_key, log_glm_usage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "vlm" / "cache"
USAGE_CSV = ROOT / "results" / "vlm" / "usage.csv"
FAIL_DIR = ROOT / "results" / "vlm" / "failures"
URL = "https://inference.baseten.co/v1/chat/completions"
MODEL = "zai-org/GLM-5.3-Flash"

USAGE_FIELDS = ["timestamp_utc", "tag", "cache_key", "prompt_tokens", "cached_tokens", "image_tokens",
                "completion_tokens", "reasoning_tokens", "finish_reason", "usd", "latency_s", "attempt", "ok"]


class RateLimiter:
    """Simple pacing: at most `rpm` requests per sliding minute."""

    def __init__(self, rpm: int = 12):
        self.rpm = rpm
        self.times: list[float] = []

    def wait(self):
        now = time.time()
        self.times = [t for t in self.times if now - t < 60]
        if len(self.times) >= self.rpm:
            time.sleep(60 - (now - self.times[0]) + 0.2)
        self.times.append(time.time())


LIMITER = RateLimiter(12)


def _key(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:32]


def _usd(usage: dict) -> float:
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return ((usage["prompt_tokens"] - cached) * GLM_RATES["input"] + cached * GLM_RATES["cached_input"]
            + usage["completion_tokens"] * GLM_RATES["output"])


def _log_usage(row: dict):
    USAGE_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not USAGE_CSV.exists()
    with USAGE_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=USAGE_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def chat(messages: list[dict], *, max_tokens: int, temperature: float = 0.0, schema: dict | None = None, model: str | None = None,
         json_mode: bool = True, tag: str = "", session: str | None = None, seed: int | None = None,
         max_attempts: int = 2, use_cache: bool = True) -> dict:
    """Return {"content": parsed_json_or_text, "usage": ..., "cached": bool, "key": ...}.

    Retries once on invalid JSON / schema failure (as required: "retry at most once"), and with
    exponential backoff on 429 / 5xx (those do not count as attempts since nothing was billed).
    Raises RuntimeError after `max_attempts` schema failures.
    """
    body = {
        "model": model or MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "none",
    }
    if (model or MODEL).startswith("zai-org/"):
        body["chat_template_args"] = {"enable_thinking": False}   # GLM-specific; other models reject unknown template args
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if seed is not None:
        body["seed"] = seed
    key = _key(body)
    cpath = CACHE / f"{key}.json"
    if use_cache and cpath.exists():
        c = json.loads(cpath.read_text())
        return {"content": c["content"], "usage": c["usage"], "cached": True, "key": key, "raw": c.get("raw")}

    headers = {"Authorization": f"Bearer {baseten_api_key()}", "Content-Type": "application/json"}
    if session:
        headers["x-session-affinity"] = session
    last_err = None
    for attempt in range(1, max_attempts + 1):
        backoff = 2.0
        while True:  # transport / rate-limit loop (unbilled)
            LIMITER.wait()
            t0 = time.time()
            try:
                r = requests.post(URL, json=body, headers=headers, timeout=180)
            except requests.RequestException as e:
                last_err = e
                time.sleep(backoff); backoff = min(backoff * 2, 60)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(backoff); backoff = min(backoff * 2, 60)
                continue
            r.raise_for_status()
            break
        latency = time.time() - t0
        res = r.json()
        usage = res["usage"]
        msg = res["choices"][0]["message"]
        text = msg.get("content") or ""
        finish = res["choices"][0].get("finish_reason")
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        if not text:
            FAIL_DIR.mkdir(parents=True, exist_ok=True)
            (FAIL_DIR / f"{key}_{attempt}.json").write_text(json.dumps(res)[:20000])
            print(f"[vlm] empty content (finish_reason={finish}, reasoning_tokens={reasoning}) for {tag}", file=sys.stderr)
        usd = _usd(usage)
        log_glm_usage(usage, note=tag)
        ok, parsed = True, text
        if json_mode:
            try:
                parsed = json.loads(text)
                if schema is not None:
                    jsonschema.validate(parsed, schema)
            except (json.JSONDecodeError, jsonschema.ValidationError) as e:
                ok, last_err = False, e
                FAIL_DIR.mkdir(parents=True, exist_ok=True)
                (FAIL_DIR / f"{key}_{attempt}.txt").write_text(text)
        _log_usage({
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "tag": tag,
            "cache_key": key, "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "image_tokens": (usage.get("prompt_tokens_details") or {}).get("image_tokens", 0),
            "completion_tokens": usage["completion_tokens"], "reasoning_tokens": reasoning, "finish_reason": finish,
            "usd": f"{usd:.7f}", "latency_s": f"{latency:.2f}", "attempt": attempt, "ok": int(ok),
        })
        if reasoning:
            print(f"[vlm] WARNING reasoning_tokens={reasoning} on {tag}", file=sys.stderr)
        if ok:
            CACHE.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps({"content": parsed, "usage": usage, "raw": text, "body_key": key}))
            return {"content": parsed, "usage": usage, "cached": False, "key": key, "raw": text}
        print(f"[vlm] attempt {attempt} invalid output for {tag}: {str(last_err)[:200]}", file=sys.stderr)
        body["messages"] = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": "Your previous reply was not valid JSON for the required schema. "
                                        "Reply again with ONLY the JSON object."}]
    raise RuntimeError(f"VLM output failed validation twice for {tag}: {last_err}")
