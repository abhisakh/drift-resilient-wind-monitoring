"""Draw the README's headline figure from the committed results.

    pip install matplotlib        # not needed by the pipeline or the dashboard
    python scripts/figures/make_readme_figures.py

Reads only results/daily_check.json, results/limit_vs_model.json and
results/engie_multivariate.json, and writes docs/figures/readme_hero.png. It
draws what the results already hold; it computes no new result. The counts it
prints on the figure are recomputed from the daily series and checked against
limit_vs_model.json, so the figure cannot disagree with the README.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "figures" / "readme_hero.png"

# Colour-blind-safe pair (blue / orange) plus a neutral ink.
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def main() -> int:
    lv = load("limit_vs_model.json")
    dc = load("daily_check.json")
    em = load("engie_multivariate.json")

    tol = lv["tolerance_k"]
    key = f"{tol:g}"                       # daily_check keys tolerances as "2"
    days = dc["case_days"][key]
    span = lv["anomaly_span"]
    lo, hi = span["from"], span["to"]

    # The counts on the figure, recomputed from the daily series and checked
    # against the artefact the README quotes.
    in_span = [d for d in days if lo <= d["day"] <= hi]
    rule = [d for d in in_span if d.get("flag") == "hot" or d.get("limit")]
    limit = [d for d in in_span if d.get("limit")]
    below = [d for d in rule if not d.get("limit")]
    flagged = lv["days_flagged"]
    assert len(rule) == flagged["rule"], (len(rule), flagged["rule"])
    assert len(limit) == flagged["limit"], (len(limit), flagged["limit"])
    assert len(below) == span["model_only"], (len(below), span["model_only"])

    # Days that were not checked (too little running) are left as gaps.
    nan = float("nan")
    x = [date.fromisoformat(d["day"]) for d in days]
    actual = [d.get("actual_k", nan) if d.get("status") == "checked" else nan
              for d in days]
    pred = [d.get("pred_k", nan) if d.get("status") == "checked" else nan
            for d in days]

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED})
    fig = plt.figure(figsize=(12, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.5, 1.1], height_ratios=[4, 1])
    ax = fig.add_subplot(gs[0, 0])
    rx = fig.add_subplot(gs[1, 0], sharex=ax)
    bx = fig.add_subplot(gs[:, 1])

    # --- Left: R80711, the daily check against the fixed limit -------------
    d0, d1 = date.fromisoformat(lo), date.fromisoformat(hi)
    for a in (ax, rx):
        a.axvspan(d0, d1, color="#f4f4f4", zorder=0)
    ax.fill_between(x, [p - tol for p in pred], [p + tol for p in pred],
                    color=BLUE, alpha=0.18, linewidth=0, zorder=1,
                    label=f"healthy prediction ±{tol:g} K")
    ax.plot(x, pred, color=BLUE, linewidth=1.5, zorder=2)
    ax.plot(x, actual, color=INK, linewidth=1.2, zorder=3,
            label="measured")
    bxs = [date.fromisoformat(d["day"]) for d in below]
    bys = [d["actual_k"] for d in below]
    ax.scatter(bxs, bys, s=42, marker="o", color=ORANGE, edgecolor="white",
               linewidth=0.8, zorder=5,
               label="hot day the 80 °C limit missed")
    ax.text(d0, 0.98, "  abnormal period", transform=ax.get_xaxis_transform(),
            va="top", color=MUTED, fontsize=10)
    ax.set_title(
        f"R80711 gearbox bearing: the model flags {flagged['rule']} days, "
        f"the 80 °C limit {flagged['limit']}",
        loc="left", color=INK, fontsize=12.5, fontweight="bold")
    ax.set_ylabel("daily mean (°C)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(labelbottom=False)
    ax.set_ylim(52, 86)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5, ncol=3)

    # Day strip: every flagged day in the abnormal period, one tick each.
    lim_all = [date.fromisoformat(d["day"]) for d in limit]
    below_all = [date.fromisoformat(d["day"]) for d in below]
    rx.scatter(lim_all, [1] * len(lim_all), marker="|", s=120, color=MUTED,
               linewidth=2)
    rx.scatter(below_all, [0] * len(below_all), marker="|", s=120,
               color=ORANGE, linewidth=2)
    rx.set_yticks([1, 0], [f"80 °C limit ({flagged['limit']})",
                           f"model only ({span['model_only']})"],
                  fontsize=9.5)
    rx.set_ylim(-0.7, 1.7)
    rx.xaxis.set_major_locator(mdates.MonthLocator())
    rx.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    for a in (ax, rx):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    rx.spines["left"].set_visible(False)
    rx.tick_params(axis="y", length=0)

    # --- Right: why the model must be retrained every month ----------------
    st = em["strategies"]
    frozen = st["frozen_2014"]["mean_rate_pct"]
    rolling = st["rolling_30d"]["mean_rate_pct"]
    labels = ["frozen in\n2014", "refreshed on\nlast 30 days"]
    vals = [frozen, rolling]
    bars = bx.bar(labels, vals, color=[MUTED, BLUE], width=0.55)
    for b, v in zip(bars, vals):
        bx.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f} %",
                ha="center", va="bottom", color=INK, fontsize=11,
                fontweight="bold")
    bx.set_title(f"Healthy turbines:\n{frozen / rolling:.1f}× fewer alarms",
                 loc="left", color=INK, fontsize=12.5, fontweight="bold")
    bx.set_ylabel("readings alarmed (%)")
    bx.set_ylim(0, frozen * 1.2)
    bx.grid(axis="y", color=GRID, linewidth=0.8)
    bx.set_axisbelow(True)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
