"""Plot the LLM comparison from outputs/llm_compare.csv (made by compare_llms.py).

Saves docs/images/llm_compare.png: report time per alert for each model,
with the average and the fact-check pass rate in the legend.

Example:
    python3 scripts/plot_llm.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

src = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/llm_compare.csv")
out = Path("docs/images/llm_compare.png")

times, passed = defaultdict(dict), defaultdict(int)
for r in csv.DictReader(open(src)):
    if r["task"] == "report":
        times[r["model"]][int(r["alert_id"])] = float(r["seconds"])
        passed[r["model"]] += r["source"] == "llm"

models = list(times)
alerts = sorted({a for m in models for a in times[m]})
colors = ["#2a6fdb", "#e8710a"]
width = 0.8 / len(models)

fig, ax = plt.subplots(figsize=(9, 4.5))
for i, m in enumerate(models):
    vals = [times[m].get(a, 0) for a in alerts]
    avg = sum(vals) / len(vals)
    xs = [j + (i - (len(models) - 1) / 2) * width for j in range(len(alerts))]
    ax.bar(xs, vals, width, color=colors[i % 2],
           label=f"{m}: avg {avg:.1f} s, fact check {passed[m]}/{len(vals)}")
    ax.axhline(avg, color=colors[i % 2], linestyle="--", linewidth=1)
ax.set_xticks(range(len(alerts)))
ax.set_xticklabels([f"Alert {a}" for a in alerts])
ax.set_ylabel("Seconds to write the report")
ax.set_title("On-device LLM incident reports on the Jetson (lower is faster)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print(f"Saved {out}")
