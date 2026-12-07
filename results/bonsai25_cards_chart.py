#!/usr/bin/env python3
"""Bonsai-2.5-27B PTQ1_0 card matrix chart.

Every number below is transcribed from a measured artifact (path in comments).
Bare-tier numbers are llama-bench -fa on; served numbers are the server's own
timings from the probe suite. Nothing here is estimated.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "bonsai25_cards_chart.png"

# ---- bare tier: llama-bench target-only -------------------------------------
# V100 32GB sm_70, PrismML b12218 (910442b):
#   /tmp/bench_lanes/results.json + results/lane_report_20261126.md
# R9700 32GB gfx1201, PrismML b12232:
#   results/bonsai25_r9700_speed_20261129.md
# Strix iGPU gfx1151, PrismML b12232:
#   benchmarks/borg-2026-10/bonsai25-ptq1-serving-bench.json (+ pp8192 281.0
#   from results/bonsai25_dflash_lora_20261129.md)
cards = ["V100 32GB", "R9700 32GB", "Strix iGPU"]
tg128 = [63.79, 56.61, 26.74]
pp512 = [884.97, 952.1, 246.58]
pp8192 = [821.65, 907.9, 281.0]
served = [61.8, 56.89, 25.65]  # served shallow, bare config

# ---- depth: bare baseline vs drafter ---------------------------------------
# bare shallow + bare @33K: prod instances probed 2026-11-30
#   (results/bonsai25_depth_bare_20261130.md, scripts/probe_depth_bare.py)
# drafter @33K: results/bonsai25_dflash_lora_20261129.md
dep_cards = ["V100 32GB", "Strix iGPU", "R9700 32GB"]
dep_shallow = [59.1, 27.6, 57.05]
dep_bare = [41.0, 13.1, 47.1]
dep_draft = [112.5, 36.4, 74.3]
dep_n4 = [None, None, 27.2]

# ---- quality (V100 only; 75q LCB, 60q HE, tau2 airline x15) ------------------
qual_labels = ["LCB 75q", "HumanEval 60q", "tau2 airline"]
qual_plain = [85.3, 70.0, 46.67]
qual_lora = [78.67, 96.67, 26.67]

fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), constrained_layout=True)
fig.suptitle("Ternary-Bonsai-2.5-27B PTQ1_0 — measured card matrix (2026-11-25 → 11-30)",
             fontsize=16, fontweight="bold")

# A. decode ------------------------------------------------------------------
ax = axes[0, 0]
x = np.arange(len(cards))
bars = ax.bar(x, tg128, 0.5, color="#4C72B0")
for r in bars:
    ax.annotate(f"{r.get_height():.1f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                ha="center", va="bottom", fontsize=10)
ax.set_xticks(x, cards)
ax.set_ylabel("decode, tokens/s")
ax.set_title("Bare decode (llama-bench tg128, -fa on)")
ax.set_ylim(0, 75)
ax.grid(axis="y", alpha=0.3)

# B. prefill -----------------------------------------------------------------
ax = axes[0, 1]
w = 0.38
b1 = ax.bar(x - w / 2, pp512, w, label="pp512", color="#55A868")
b2 = ax.bar(x + w / 2, pp8192, w, label="pp8192", color="#9FD3B0")
for bars in (b1, b2):
    for r in bars:
        ax.annotate(f"{r.get_height():.0f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                    ha="center", va="bottom", fontsize=9)
ax.set_xticks(x, cards)
ax.set_ylabel("prefill, tokens/s")
ax.set_title("Prefill throughput by card")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

# C. depth -------------------------------------------------------------------
ax = axes[1, 0]
xd = np.arange(len(dep_cards))
w = 0.2
series = [
    (dep_shallow, "bare, shallow", "#C7D9EC", -1.5),
    (dep_bare, "bare @33K", "#4C72B0", -0.5),
    (dep_draft, "+DFlash2 n7 @33K", "#C44E52", 0.5),
    (dep_n4, "+DFlash2 n4 @33K", "#E8A3A5", 1.5),
]
for vals, lab, col, off in series:
    bars = ax.bar(xd + off * w, [v or 0 for v in vals], w, label=lab, color=col)
    for r, v in zip(bars, vals):
        if v is None:
            ax.annotate("n/m", (r.get_x() + r.get_width() / 2, 2), ha="center", va="bottom", fontsize=7)
        else:
            ax.annotate(f"{v:.1f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=7.5)
for i, (b, d) in enumerate(zip(dep_bare, dep_draft)):
    ax.annotate(f"{d / b:.2f}x", (xd[i] + 0.5 * w, d), textcoords="offset points",
                xytext=(0, 15), ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(xd, dep_cards)
ax.set_ylabel("decode, tokens/s")
ax.set_title("Depth economics: n7 pays at 33K on every card, n4 loses to bare")
ax.set_ylim(0, 132)
ax.legend(fontsize=7.5, loc="upper right", ncol=2)
ax.grid(axis="y", alpha=0.3)

# D. quality -----------------------------------------------------------------
ax = axes[1, 1]
xq = np.arange(len(qual_labels))
w = 0.38
b1 = ax.bar(xq - w / 2, qual_plain, w, label="plain PTQ1_0", color="#4C72B0")
b2 = ax.bar(xq + w / 2, qual_lora, w, label="+DFlash2 + Uncensored LoRA 1.25", color="#C44E52")
for bars in (b1, b2):
    for r in bars:
        ax.annotate(f"{r.get_height():.1f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                    ha="center", va="bottom", fontsize=9)
ax.set_xticks(xq, qual_labels)
ax.set_ylabel("pass / reward, %")
ax.set_title("Quality on V100 (only card with quality runs)")
ax.set_ylim(0, 110)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

fig.get_layout_engine().set(rect=(0, 0.07, 1, 1))
foot = fig.text(0.5, 0.015,
                "Bare rows = prod probes (q4_0 KV) except R9700 (f16, own window); drafter rows f16 KV. "
                "33K probe runs 96-100% accept, so the depth gains are upper bounds.",
                ha="center", fontsize=8.5, color="#444444")
fig.canvas.draw()
max_w = 0.96 * fig.get_size_inches()[0] * fig.dpi
box = foot.get_window_extent()
if box.width > max_w:  # shrink until the one-line footer fits the canvas
    foot.set_fontsize(foot.get_fontsize() * max_w / box.width * 0.98)

fig.savefig(OUT, dpi=170)
print("wrote", OUT)

# machine-readable copy next to the figure
data = {
    "model": "prism-ml/Ternary-Bonsai-2.5-27B PTQ1_0 (sha 929560ec...)",
    "bare_llama_bench": {
        "V100 32GB (PrismML b12218)": {"tg128": 63.79, "pp512": 884.97, "pp2048": 873.19, "pp8192": 821.65},
        "R9700 32GB (PrismML b12232)": {"tg128": 56.61, "pp512": 952.1, "pp8192": 907.9},
        "Strix iGPU (PrismML b12232)": {"tg128": 26.74, "pp512": 246.58, "pp2048": 257.1, "pp8192": 281.0},
    },
    "served_shallow_bare": {"V100": 61.8, "R9700": 56.89, "iGPU": 25.65},
    "drafter_lora": {
        "V100 +DFlash2": {"shallow": 52.0, "at_33k": 112.6, "prefill_8k": 723.5, "accept": 0.47},
        "V100 +DFlash2 +LoRA": {"shallow": 56.95, "at_33k": 112.45, "prefill_8k": 705.9, "accept": 0.533},
        "R9700 +DFlash2 n7": {"shallow": 32.54, "accept": 0.276},
        "R9700 +DFlash2 n4 pmin0": {"shallow": 16.16, "accept": 0.433},
        "iGPU +DFlash2 +LoRA": {"shallow": 16.0, "at_33k": 36.4, "prefill_8k": 267.5, "accept": 0.445},
    },
    "depth_33k": {
        "note": "V100/iGPU bare rows = prod probes 2026-11-30 (q4_0 KV, 4 slots); R9700 = dedicated window 2026-11-30, all three configs f16 KV -c 65536 -np 1; drafter rows elsewhere f16 KV single-slot",
        "V100 32GB": {"bare_shallow": 59.1, "bare_33k": 41.0, "dflash2_n7_33k": 112.5, "gain": 2.74},
        "Strix iGPU": {"bare_shallow": 27.6, "bare_33k": 13.1, "dflash2_n7_33k": 36.4, "gain": 2.78},
        "R9700 32GB": {"bare_shallow": 57.05, "bare_33k": 47.1, "dflash2_n7_33k": 74.3, "dflash2_n4_33k": 27.2, "gain": 1.58},
    },
    "quality_V100": {
        "plain": {"lcb75": 85.3, "humaneval60": 70.0, "tau2": 0.4667},
        "+DFlash2 +LoRA": {"lcb75": 78.67, "humaneval60": 96.67, "tau2": 0.2667},
    },
}
(Path(__file__).resolve().parent / "bonsai25_cards_chart.json").write_text(json.dumps(data, indent=1) + "\n")
print("wrote json")
