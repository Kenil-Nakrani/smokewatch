"""Compare two on-device LLMs on the SmokeWatch alert log.

For each alert: each model writes a report, we fact check it, and time it.
Then each model answers a few questions about the log.
Results are printed and saved to outputs/llm_compare.csv and outputs/llm_reports.md.

Example (inside the smokewatch container):
    python3 scripts/compare_llms.py --limit 10
"""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import store  # noqa: E402
from backend.llm import MODELS, OllamaClient, answer_question, write_report  # noqa: E402

QUESTIONS = [
    "How many alerts are in the log?",
    "Which camera had the most recent Confirmed Fire alert?",
    "What was the reason for the latest alert?",
    "What is the wind speed at the camera?",  # not in the log on purpose
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--limit", type=int, default=10, help="alerts to report on")
    args = ap.parse_args()

    alerts = store.list_alerts()
    if not alerts:
        print("Alert log is empty. Run scripts/run_sequence.py on a FIgLib sequence first.")
        return
    client = OllamaClient()
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    rows, md = [], ["# SmokeWatch 2: LLM reports\n"]

    for model in args.models:
        md.append(f"\n## {model}\n")
        for a in alerts[:args.limit]:
            r = write_report(a, model, client)
            rows.append({"task": "report", "model": model, "alert_id": a["id"],
                         "source": r["source"], "seconds": r["seconds"],
                         "check": r["check"], "text": r["text"]})
            md.append(f"**Alert {a['id']}** ({r['source']}, {r['seconds']} s): {r['text']}\n")
            print(f"{model:12s} alert {a['id']:3d}  {r['source']:8s} {r['seconds']:5.1f}s  {r['check']}")
        for q in QUESTIONS:
            r = answer_question(q, alerts, model, client)
            rows.append({"task": "qa", "model": model, "alert_id": "", "source": r["source"],
                         "seconds": r["seconds"], "check": q, "text": r["text"]})
            md.append(f"**Q:** {q}  \n**A** ({r['seconds']} s): {r['text']}\n")
            print(f"{model:12s} Q: {q}\n{'':12s} A: {r['text']}  ({r['seconds']}s)")

    with open(out / "llm_compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "llm_reports.md").write_text("\n".join(md))

    print("\nSummary (reports):")
    for model in args.models:
        rep = [r for r in rows if r["model"] == model and r["task"] == "report"]
        passed = sum(r["source"] == "llm" for r in rep)
        avg = sum(r["seconds"] for r in rep) / len(rep)
        print(f"  {model:12s} passed fact check {passed}/{len(rep)}  avg {avg:.1f} s")
    print("Saved outputs/llm_compare.csv and outputs/llm_reports.md")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
