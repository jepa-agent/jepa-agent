"""Per-replan planning time, full-batch vs active-set loop, from benchmark run dirs.

Expects ``<bench>/{old,new}{suffix}_s{seed}/per_iter_logs.json`` (one line per
replan with ``t_act_s`` and ``n_active``) and ``logs.json`` (``final_eval/*``).
Run with ``uv run --with matplotlib python plot_time_per_replan.py <bench>``.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOOPS = {
    "old": ("full-batch loop (plan all rows)", "#2a78d6"),
    "new": ("active-set loop (plan live rows)", "#eb6834"),
}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def load(run_dir: Path):
    lines = (run_dir / "per_iter_logs.json").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    success = None
    for line in (run_dir / "logs.json").read_text().splitlines():
        success = json.loads(line).get("final_eval/success_rate", success)
    return (
        np.array([r["step"] for r in rows]),
        np.array([r["t_act_s"] for r in rows]),
        np.array([r["n_active"] for r in rows]),
        success,
    )


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path, help="directory holding the <arm>_s<seed> run dirs")
    ap.add_argument(
        "--columns",
        default=":baseline (no straightening),_str:straightened",
        help="comma-separated <suffix>:<title> pairs",
    )
    ap.add_argument("--seeds", default="100,101")
    ap.add_argument("--batch", type=int, default=50, help="episodes per run")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    columns = [tuple(c.split(":", 1)) for c in args.columns.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    fig, axes = plt.subplots(
        2,
        len(columns),
        figsize=(6.5 * len(columns) + 0.5, 7.2),
        sharex="col",
        sharey="row",
        gridspec_kw={"height_ratios": [3, 1.6], "hspace": 0.12, "wspace": 0.06, "bottom": 0.2},
        squeeze=False,
    )
    fig.patch.set_facecolor(SURFACE)
    for col, (suffix, title) in enumerate(columns):
        ax_t, ax_n = axes[0, col], axes[1, col]
        totals = {}
        max_step = 1
        for loop, (label, color) in LOOPS.items():
            t_tot, n_tot, srs, last = [], [], [], None
            for i, seed in enumerate(seeds):
                step, t, n, sr = load(args.bench / f"{loop}{suffix}_s{seed}")
                # the old loop planned every row; the new one only the live rows
                planned = np.full_like(n, args.batch) if loop == "old" else n
                t_tot.append(t.sum())
                n_tot.append(planned.sum())
                srs.append(sr)
                max_step = max(max_step, int(step[-1]))
                bold = i == 0
                kw = dict(color=color, lw=2 if bold else 1.2, alpha=1 if bold else 0.55)
                legend = label if bold and col == 0 else None
                ax_t.plot(step, t, marker="o", ms=4, label=legend, **kw)
                ax_n.plot(step, planned, marker="o", ms=4, **kw)
                if bold:
                    last = (step[-1], t[-1])
            assert last is not None
            ax_t.annotate(
                f"{last[1]:.1f}s",
                last,
                xytext=(6, 0),
                textcoords="offset points",
                color=INK2,
                fontsize=9,
                va="center",
            )
            totals[loop] = (np.mean(t_tot), np.mean(n_tot), srs)
        old, new = totals["old"], totals["new"]
        ax_t.set_title(title, color=INK, fontsize=11, loc="left")
        ax_n.set_xlim(0.5, max_step + 0.5)
        ax_n.set_xticks(range(1, max_step + 1))
        ax_n.set_xlabel("replan index", color=INK2, fontsize=10)
        pos = ax_n.get_position()
        success = " -> ".join("/".join(f"{x:.2f}" for x in srs) for srs in (old[2], new[2]))
        fig.text(
            pos.x0,
            pos.y0 - 0.085,
            f"total act time  {old[0]:.0f}s -> {new[0]:.0f}s  (x{old[0] / new[0]:.1f})\n"
            f"rows planned  {old[1]:.0f} -> {new[1]:.0f}\n"
            f"success  {success}",
            fontsize=9,
            color=INK2,
            va="top",
            ha="left",
        )
    for ax in axes.ravel():
        style(ax)
    axes[0, 0].set_ylabel("seconds in agent.act per replan", color=INK2, fontsize=10)
    axes[1, 0].set_ylabel("rows planned per replan", color=INK2, fontsize=10)
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylim(0, args.batch * 1.1)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="center right", labelcolor=INK2)
    faint = f", faint: seed {seeds[1]}" if len(seeds) > 1 else ""
    fig.suptitle(
        f"MPC planning time per replan (bold: seed {seeds[0]}{faint})",
        color=INK,
        fontsize=11,
        x=0.01,
        ha="left",
        y=0.98,
    )
    out = args.out or args.bench / "time_per_replan.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print("saved", out)


if __name__ == "__main__":
    main()
