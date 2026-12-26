import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / "work/results/rq1_map.csv"
WIDTH, HEIGHT = 7.2, 4.8
INK, MUTED, RULE = "#17232d", "#50616f", "#d6e0e6"
TEAL, NAVY, ORANGE, PLUM = "#117d72", "#204968", "#a65c2f", "#853c71"
STYLES = {
    "J_s11": (r"$J$   Joint", TEAL, "o", "-", 4.1),
    "I_s11": (r"$I$   Independent", NAVY, "s", "-", 4.5),
    "R_LS": (r"$R_{\mathrm{LS}}$   Locked LS", ORANGE, "^", (0, (4, 1.8)), 4.5),
    "R_corr": (r"$R_{\mathrm{corr}}$   Correlation", PLUM, "+", (0, (2.5, 2)), 3.6),
}

PANELS = [
    ("none", "A   No post-processing", [0, 10, 20, 30, 40], [0, 1, 2]),
    ("jpeg80", "B   JPEG 80", [0, 2, 4, 6, 8], [0, 0.04, 0.08]),
    ("jpeg50", "C   JPEG 50", [0, 0.4, 0.8, 1.2, 1.6], [0, 0.04, 0.08]),
    ("resize05", "D   Half-scale resize", [0, 0.1, 0.2, 0.3, 0.4, 0.5], [0, 0.04, 0.08]),
]


def read_curves():
    curves = {(t, m): {} for t, *_ in PANELS for m in STYLES}
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["T"], row["method"]
            a = round(float(row["alpha"]), 2)
            if a in curves[key] or int(row["n"]) != 10000:
                raise ValueError(f"Unexpected cell {key}, alpha={a}")
            curves[key][a] = 100 * float(row["rate"])
    if any(set(curve) != {i / 20 for i in range(1, 20)} for curve in curves.values()):
        raise ValueError("Each curve requires the original 19 blend ratios.")
    return curves


def visual(method):
    _, color, marker, line, ms = STYLES[method]
    return dict(color=color, marker=marker, markersize=ms, linestyle=line,
                linewidth=1.3 if method != "R_corr" else 0.9,
                markerfacecolor="white" if method == "I_s11" else color,
                markeredgecolor=color if method in ("I_s11", "R_corr") else "white",
                markeredgewidth=0.85 if method in ("I_s11", "R_corr") else 0.55)


def axis(fig, left, bottom, height, ticks, lower=False):
    ax = fig.add_axes([left / WIDTH, bottom / HEIGHT, 3.05 / WIDTH, height / HEIGHT])
    ax.set_xlim(0.029, 0.971)
    ax.set_ylim(0, ticks[-1] * 1.12)
    ax.set_facecolor("#f3f7fa" if lower else "white")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, linewidth=0.55)
    ax.axvline(0.5, color="#acbec8", ls=(0, (2, 2)), lw=0.65, zorder=0)
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    x = (0.05, 0.20, 0.35, 0.50, 0.65, 0.80, 0.95)
    ax.set_xticks(x, [f"{v:.2f}" for v in x])
    ax.tick_params(color="#8396a3", labelcolor=INK, length=2, width=0.65, pad=3)
    ax.tick_params(axis="x", labelbottom=lower, bottom=lower)
    for edge in ("bottom", "left"):
        ax.spines[edge].set_color("#9eafb9")
        ax.spines[edge].set_linewidth(0.65)
    return ax


def main():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.1, "text.color": INK,
        "axes.spines.right": False, "axes.spines.top": False, "pdf.fonttype": 42,
    })
    data = read_curves()
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    legend = [Line2D([], [], label=STYLES[m][0], **visual(m)) for m in STYLES]
    fig.legend(handles=legend, loc="upper center", ncol=4, frameon=False,
               borderaxespad=0.58, borderpad=0.15, handlelength=2.9,
               handletextpad=0.55, columnspacing=2.35, fontsize=8.6)
    for i, (t, title, regular, zoom) in enumerate(PANELS):
        left, bottom = (0.60, 4.05)[i % 2], (2.54, 0.43)[i // 2]
        high = axis(fig, left, bottom + 0.59, 1.07, regular)
        low = axis(fig, left, bottom, 0.46, zoom, lower=True)
        high.set_title(title, loc="left", color=INK, weight="bold", pad=3.7, fontsize=9.0)
        peak = max(data[t, "J_s11"].values())
        high.set_title(f"Joint peak  {peak:.2f}%", loc="right", color=TEAL, pad=3.7, fontsize=8.2)
        for m in STYLES:
            ax = high if m in ("J_s11", "R_LS") else low
            points = sorted(data[t, m].items())
            ax.plot(*zip(*points), **visual(m), clip_on=False)
        if max(data[t, "R_corr"].values()) > 0:
            x, y = max(data[t, "R_corr"].items(), key=lambda pair: pair[1])
            low.annotate(rf"$R_{{\mathrm{{corr}}}}$  {y:.2f}%", (x, y),
                         xytext=(0.514, 0.32), textcoords="axes fraction", color=PLUM, ha="center",
                         va="center", arrowprops=dict(arrowstyle="->", lw=0.7, color=PLUM,
                                                      shrinkB=3, shrinkA=2))
        elif not any(data[t, "I_s11"].values()):
            low.text(0.5, 0.58, "Both zero at all 19 ratios", ha="center", va="center",
                     color=MUTED, transform=low.transAxes,
                     bbox=dict(facecolor=low.get_facecolor(), edgecolor="none", pad=1.7))
        if i % 2 == 0:
            fig.text(0.017, (bottom + 0.82) / HEIGHT, "Exact recovery (%)",
                     rotation=90, va="center", ha="center", fontsize=8.7)
    fig.text(0.538, 0.014, r"Blend ratio $\alpha$", ha="center", va="bottom", fontsize=8.7)
    fig.savefig(ROOT / "range_panels.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
