"""Generate the paired comparison from the archived records, with no training or inference."""
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

from verify import ROOT, verified_data

INK, SUB, GRID = "#14273d", "#455a70", "#dfe6ed"
BLUE, ORANGE, GREY = "#165ca6", "#bf480d", "#465563"
STYLES = {
    "Frozen": dict(color=BLUE, marker="o", markerfacecolor="white", markeredgewidth=1.8),
    "Trainable": dict(color=ORANGE, marker="D", markerfacecolor=ORANGE, markeredgewidth=0),
}
DASH = dict(color=GREY, linestyle=(0, (4, 3)), lw=1.8)


def label(ax, xy, text, color, dy, ha="center", dx=0):
    ax.annotate(text, xy=xy, xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="bottom" if dy > 0 else "top", color=color, weight="bold",
                fontsize=10.3, bbox=dict(facecolor="white", edgecolor="none", pad=1.3, alpha=.95))


def draw(curves, baseline):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": GRID,
                         "xtick.color": SUB, "ytick.color": SUB})
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), sharey="row")
    fig.subplots_adjust(left=.078, right=.975, bottom=.135, top=.756, hspace=.36, wspace=.16)
    fig.text(.034, .935, "Frozen vs. trainable Abstractor", fontsize=22, weight="bold")
    fig.text(.035, .893, "InternVL3.5-1B   /   Epoch-6 LoRA   /   Interleaving   /   1,000 PGM neutral validation questions",
             fontsize=12, color=SUB)
    handles = [Line2D([], [], lw=2.2, ms=7, **style, label=name + " Abstractor")
               for name, style in STYLES.items()]
    handles.append(Line2D([], [], **DASH, label="Equal-weight log-probability average"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.034, .843), ncol=3,
               frameon=False, handlelength=3.2, columnspacing=2.7, borderaxespad=0, fontsize=11)
    common = min(c[-1]["update"] for c in curves.values())
    last = max(c[-1]["update"] for c in curves.values())
    for col, limit in enumerate([common, last]):
        title = "Shared training range" if col == 0 else "Full validation history"
        axes[0, col].set_title(f"{title}   ·   0–{limit:,} updates", weight="bold",
                               loc="left", fontsize=12, pad=12)
        for row, key in enumerate(("loss", "accuracy")):
            ax = axes[row, col]
            scale = 1 if row == 0 else 100
            ax.set_axisbelow(True)
            ax.yaxis.grid(color=GRID, lw=.8)
            ax.set_xlim(-.025 * limit, limit * 1.025)
            ax.set_xticks(range(0, common + 1, 500) if col == 0 else [0, 2000, 4000, 6000, 8000, last])
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.tick_params(axis="both", length=0, pad=7, labelleft=True)
            if row == 0:
                ax.set_ylim(.845, 1.141)
                ax.set_yticks([.90, .95, 1, 1.05, 1.10])
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
            else:
                ax.set_ylim(59, 69.1)
                ax.set_yticks([60, 62, 64, 66, 68])
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
                ax.set_xlabel("Optimizer updates", labelpad=8, weight="medium")
            ref = baseline[key] * scale
            ax.axhline(ref, **DASH, zorder=2)
            if row == 0:
                label(ax, (0, ref), f"Average  {ref:.4f}", GREY, -5, ha="left")
            elif not col:
                label(ax, (0, ref), f"Average  {ref:.1f}%", GREY, 6, ha="left")
            for name, data in curves.items():
                points = [p for p in data if p["update"] <= limit]
                ms = (8.8 if name == "Frozen" else 6.1) - col * 1.1
                ax.plot([p["update"] for p in points], [p[key] * scale for p in points],
                        lw=2.2, ms=ms, **STYLES[name], zorder=3)
    for col, name in enumerate(("Trainable", "Frozen")):
        best = min(curves[name], key=lambda r: r["loss"])
        label(axes[0, col], (best["update"], best["loss"]),
              f'{name} min  {best["loss"]:.4f}', STYLES[name]["color"], -13)
        peak = max(curves[name], key=lambda r: r["accuracy"])
        if not col:
            assert all(any(p["update"] == peak["update"] and p["accuracy"] == peak["accuracy"]
                           for p in series) for series in curves.values())
        text = ("Both" if col == 0 else "Frozen") + f'  {peak["accuracy"]:.1%}'
        label(axes[1, col], (peak["update"], peak["accuracy"] * 100), text,
              INK if col == 0 else BLUE, 9)
        end = curves[name][-1]
        label(axes[1, col], (end["update"], end["accuracy"] * 100),
              f'{name} last  {end["accuracy"]:.1%}', STYLES[name]["color"], -24, ha="right")
    fig.text(.035, .028,
             "Checks every 500 updates. The frozen run trained the connector alone for 500 updates. "
             "The trainable run updated LoRA from the start.",
             fontsize=10.3, color=SUB)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "validation.png", dpi=170)
    fig.savefig(out / "validation.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    curves, baseline, paired = verified_data()
    draw(curves, baseline)
    (ROOT / "comparison.json").write_text(json.dumps({
        "split": "PGM neutral validation", "selection": "minimum validation cross-entropy",
        "average_log_probability": baseline, "validation": curves,
        "paired_against_average": paired}, indent=2) + "\n")
