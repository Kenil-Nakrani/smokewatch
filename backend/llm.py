"""On-device LLM layer for SmokeWatch 2 (runs through Ollama on the Jetson).

Two jobs:
1. write_report(): turn one alert into a short incident report.
2. answer_question(): answer a question using only the alert log.

Safety rules:
- The LLM never changes an alert level. It only writes text about alerts
  the rule engine already made.
- Every report is fact checked. If it fails the check, times out or Ollama
  is down, we fall back to a fixed template, so a report always exists.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from datetime import datetime

OLLAMA_URL = "http://localhost:11434"
MODELS = ["llama3.2:3b", "qwen2.5:3b"]
TIMEOUT_S = 30
NOT_FOUND = "Not in the alert log."
LEVELS = ["Clear", "Watch", "Possible Fire", "Confirmed Fire", "Feed Issue"]


class OllamaClient:
    """Small wrapper around the Ollama HTTP API (no extra packages needed)."""

    def __init__(self, url: str = OLLAMA_URL, timeout: float = TIMEOUT_S):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def generate(self, model: str, prompt: str) -> str:
        body = json.dumps({
            "model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": 0, "num_predict": 200},
        }).encode()
        req = urllib.request.Request(f"{self.url}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["response"].strip()


def alert_facts(alert: dict) -> dict:
    """The only facts the LLM is allowed to use, from one alert-log row."""
    return {
        "alert_id": alert["id"],
        "time": datetime.fromtimestamp(alert["created"]).strftime("%Y-%m-%d %H:%M:%S"),
        "camera": alert["source"],
        "frame": alert["frame_index"],
        "level": alert["level"],
        "reason": alert["reason"],
        "operator_feedback": alert.get("feedback") or "none yet",
    }


def template_report(facts: dict) -> str:
    """Fixed fallback report. Always correct because it only copies facts."""
    return (f"Alert {facts['alert_id']}: {facts['level']} on camera {facts['camera']} "
            f"at {facts['time']} (frame {facts['frame']}). Reason: {facts['reason']}. "
            f"Operator feedback: {facts['operator_feedback']}. "
            "Please check the snapshot and confirm or mark as false alarm.")


def _numbers(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\d+", text)}


def fact_check(report: str, facts: dict) -> tuple[bool, str]:
    """Pass only if every number comes from the facts and the level is unchanged."""
    if not report:
        return False, "empty report"
    extra = _numbers(report) - _numbers(json.dumps(facts))
    if extra:
        return False, f"numbers not in the alert: {sorted(extra)}"
    low = report.lower()
    if facts["level"].lower() not in low:
        return False, "alert level missing"
    for lvl in LEVELS:
        if lvl != facts["level"] and " " in lvl and lvl.lower() in low:
            return False, f"mentions a different level: {lvl}"
    return True, "ok"


REPORT_PROMPT = """You write short incident reports for a wildfire smoke camera system.
Use ONLY the facts below. Do not add numbers, places, or causes that are not in the facts.
Do not change the alert level. Write 2 to 3 sentences in plain English.
Mention the alert level exactly as written, the camera, the time and the reason.
End by asking the operator to check the snapshot.

Facts (JSON):
{facts}

Report:"""


def write_report(alert: dict, model: str, client: OllamaClient | None = None) -> dict:
    """Returns {text, source ('llm' or 'template'), model, seconds, check}."""
    client = client or OllamaClient()
    facts = alert_facts(alert)
    start = time.time()
    try:
        text = client.generate(model, REPORT_PROMPT.format(facts=json.dumps(facts, indent=1)))
        ok, why = fact_check(text, facts)
    except Exception as e:  # timeout, Ollama down, bad reply
        text, ok, why = "", False, f"llm error: {type(e).__name__}"
    secs = round(time.time() - start, 2)
    if ok:
        return {"text": text, "source": "llm", "model": model, "seconds": secs, "check": why}
    return {"text": template_report(facts), "source": "template", "model": model,
            "seconds": secs, "check": why}


QA_PROMPT = """You answer questions about a wildfire smoke camera alert log.
Use ONLY the alert log below. If the answer is not in the log, reply exactly:
{not_found}
Answer in 1 to 2 short sentences.

For any "how many" question, use the Totals line. Do not count yourself.

Alert log (Totals line, then one JSON object per line, newest first):
{log}

Question: {question}
Answer:"""


def answer_question(question: str, alerts: list[dict], model: str,
                    client: OllamaClient | None = None, max_alerts: int = 30) -> dict:
    """Q&A over the alert log. Falls back to NOT_FOUND on errors or made-up numbers."""
    client = client or OllamaClient()
    if not alerts:
        return {"text": NOT_FOUND, "source": "empty log", "model": model, "seconds": 0.0}
    facts = [alert_facts(a) for a in alerts[:max_alerts]]
    # Small LLMs count badly, so Python counts and the LLM just reads the totals.
    totals = {"total_alerts": len(facts)}
    totals.update({lvl: sum(f["level"] == lvl for f in facts) for lvl in LEVELS})
    log = "Totals: " + json.dumps(totals) + "\n" + "\n".join(json.dumps(f) for f in facts)
    start = time.time()
    try:
        text = client.generate(model, QA_PROMPT.format(not_found=NOT_FOUND, log=log,
                                                       question=question))
        counts = {sum(f["level"] == lvl for f in facts) for lvl in LEVELS}
        allowed = _numbers(log) | _numbers(question) | {len(facts)} | counts
        if not text or _numbers(text) - allowed:
            text, source = NOT_FOUND, "blocked (made-up numbers)"
        else:
            source = "llm"
    except Exception as e:
        text, source = NOT_FOUND, f"llm error: {type(e).__name__}"
    return {"text": text, "source": source, "model": model,
            "seconds": round(time.time() - start, 2)}
