from pathlib import Path
import csv
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
ORIGINAL = PROJECT / "work"
FOLLOWUP = PROJECT / "work_followup" / "ss_overlap_followup_v1"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

BLUE = "#204968"
TEAL = "#117d72"
ORANGE = "#a65c2f"
MUTED = "#5a6470"
INK = "#17232d"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def image_for_job(jobs, job_index):
    source, key, split = (int(value) for value in jobs[job_index])
    if split != 3 or key < 0:
        raise ValueError("The illustrated pair must use registered FI outputs")
    with Image.open(ORIGINAL / "data/images/FI" / f"k{key:04d}" / f"{source:06d}.png") as image:
        return np.array(image.convert("RGB"))


def observed_query(source_a, source_b, alpha):
    mixed = alpha * source_a.astype(np.float32) + (1.0 - alpha) * source_b.astype(np.float32)
    pixels = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="JPEG", quality=50, subsampling=2, optimize=False)
    stream.seek(0)
    with Image.open(stream) as image:
        return np.array(image.convert("RGB"))


def step_label(ax, x, y, title, detail):
    ax.text(x, y + 0.031, title, ha="center", va="center",
            color=BLUE, fontweight="bold", fontsize=10.4)
    ax.text(x, y - 0.031, detail, ha="center", va="center",
            color=INK, fontsize=9.4)


def arrow(ax, center_x, y):
    half_length = 0.043 / 2
    ax.add_patch(FancyArrowPatch(
        (center_x - half_length, y), (center_x + half_length, y),
        arrowstyle="-|>", mutation_scale=10, linewidth=0.9,
        color=MUTED, shrinkA=1, shrinkB=1,
    ))


def format_set(values):
    ids = [str(int(value)) for value in values if value >= 0]
    return "{" + ", ".join(ids) + "}" if ids else "empty set"


def framework():


    row = 693
    jobs = np.load(ORIGINAL / "data/manifests/decode_jobs.npy")
    with np.load(ORIGINAL / "data/manifests/queries_FI_G2.npz") as manifest:
        a = image_for_job(jobs, int(manifest["job_a"][row]))
        b = image_for_job(jobs, int(manifest["job_b"][row]))
        alpha = float(manifest["alpha"][row])
        transform = int(manifest["t"][row])
        ids = (int(manifest["id1"][row]), int(manifest["id2"][row]))
        pair = int(manifest["pair"][row])
    if transform != 2:
        raise ValueError("Recorded transform for the figure must be JPEG 50")
    query = observed_query(a, b, alpha)
    feature = np.load(ORIGINAL / "data/features/sealed/FI_G2.npy", mmap_mode="r")[row]
    with np.load(ORIGINAL / "results/predictions/FI_J_s11.npz") as joint:
        candidates = joint["G2_cand"][row].tolist()
        joint_output = format_set(joint["G2_out"][row])
    with np.load(ORIGINAL / "results/predictions/FI_I_s11.npz") as independent:
        independent_output = format_set(independent["G2_out"][row])
    with np.load(ORIGINAL / "results/predictions/FI_R_LS.npz") as mixture:
        mixture_output = format_set(mixture["G2_out"][row])


    content_height = 4.35
    gap_inches = 0.18
    height = content_height + 2 * gap_inches
    fig = plt.figure(figsize=(8.9, height), facecolor="white")

    def panel(bottom, top, gaps_below):
        offset = gaps_below * gap_inches
        ax = fig.add_axes([0, (bottom * content_height + offset) / height,
                           1, (top - bottom) * content_height / height])
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom, top)
        return ax

    ax = panel(0.492, 1.0, 2)
    ax.text(0.035, 0.94, "A   From two generated sources to one query",
            color=INK, fontsize=10.2, fontweight="bold")
    ax.text(0.97, 0.94, f"Original FI-G2, pair {pair}  |  SD 2.1 + Stable Signature",
            color=MUTED, fontsize=7.8, ha="right")
    for x, pixels, title in [
        (0.073, a, f"Source A  |  key {ids[0]}"),
        (0.298, b, f"Source B  |  key {ids[1]}"),
        (0.75, query, "Query seen by verifier"),
    ]:
        tile = ax.inset_axes([x, 0.565, 0.162, 0.328], transform=ax.transData)
        tile.imshow(pixels, interpolation="antialiased")
        tile.set_axis_off()
        ax.text(x + 0.081, 0.548, title, ha="center", va="top",
                color=INK, fontsize=8.1, fontweight="bold")
    ax.text(0.265, 0.73, "+", fontsize=15, color=BLUE, ha="center", va="center")
    arrow(ax, 0.4905, 0.731)
    step_label(ax, 0.605, 0.731, "Full-frame blend",
               rf"$\alpha={alpha:.2f}$, then JPEG 50")
    arrow(ax, 0.7205, 0.731)

    ax = panel(0.169, 0.492, 1)
    ax.text(0.035, 0.463, "B   Compare decisions on the same recorded features",
            color=INK, fontsize=10.2, fontweight="bold", va="center")
    step_label(ax, 0.169, 0.312, "Frozen 48-bit extractor",
               "48 recorded feature coordinates")
    stripe = ax.inset_axes([0.054, 0.202, 0.23, 0.022], transform=ax.transData)
    limit = float(np.max(np.abs(feature)))
    stripe.imshow(feature.reshape(1, -1), aspect="auto", cmap="RdBu_r",
                  interpolation="nearest", vmin=-limit, vmax=limit)
    stripe.set_axis_off()
    step_label(ax, 0.479, 0.312, "Shared top-32 retrieval",
               f"First keys: {candidates[0]}, {candidates[1]}, {candidates[2]}, ...")
    ax.text(0.817, 0.398, "Recorded outputs", ha="center", va="center",
            color=TEAL, fontweight="bold", fontsize=10.4)
    for y, rule, result in [
        (0.340, "Independent", independent_output),
        (0.286, "Locked LS", mixture_output),
        (0.232, "Joint", joint_output),
    ]:
        ax.text(0.704, y, rule, ha="left", va="center", fontsize=9.4, color=INK)
        ax.text(0.930, y, result, ha="right", va="center", fontsize=9.4, color=INK)
    arrow(ax, 0.3320, 0.312)
    arrow(ax, 0.6370, 0.312)

    ax = panel(0.0, 0.169, 0)
    ax.text(0.035, 0.137, "C   Locked confirmation",
            color=INK, fontsize=10.2, fontweight="bold")
    ax.text(0.036, 0.056,
            "CA2  |  40,000 pairs per group", fontsize=8.0, color=BLUE, fontweight="bold")
    arrow(ax, 0.2985, 0.062)
    ax.text(0.352, 0.056, "Lock a threshold for each rule", fontsize=8.0,
            color=BLUE, fontweight="bold")
    arrow(ax, 0.6270, 0.062)
    ax.text(0.68, 0.056, "FI2  |  recovery and false attribution", fontsize=8.0,
            color=TEAL, fontweight="bold")
    fig.savefig(HERE / "experimental_framework.pdf", dpi=260)
    plt.close(fig)


def source_accuracy(ax):
    with (ORIGINAL / "results/rq1_source_bits.csv").open(encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row["T"] == "none"]
    x = [float(row["alpha"]) for row in rows]
    for source, color, style in [("A", BLUE, "-"), ("B", ORANGE, "--")]:
        y = [100.0 * float(row[f"bit_acc_{source}"]) for row in rows]
        ax.plot(x, y, color=color, linestyle=style, linewidth=1.65, label=f"Source {source}")
    ax.axhline(50, color="#8b969e", linewidth=0.7, linestyle=":")
    ax.set(xlabel=r"Blend ratio $\alpha$", ylabel="Bit accuracy (%)",
           xlim=(0.05, 0.95), ylim=(47, 102))
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.8,
              handlelength=1.4, columnspacing=0.9, handletextpad=0.5)
    ax.set_title("A  Source evidence before post-processing", loc="left", fontweight="bold")


def similarity(ax):
    data = read_json(ORIGINAL / "results/e5_results.json")["RQ1"]["rho_bins"]
    for method, label, color, marker in [
        ("J_s11", "Joint", TEAL, "o"), ("I_s11", "Independent", BLUE, "s"),
        ("R_LS", "Locked LS", ORANGE, "^"),
    ]:
        ax.plot(range(5), [100 * row["rate"] for row in data[method]], marker=marker,
                linewidth=1.5, markersize=3.5, color=color, label=label)
    ax.set_xticks(range(5), ["<.0625", ".0625–.125", ".125–.1875", ".1875–.25", "≥.25"],
                  fontsize=6.6)
    ax.set(xlabel=r"Absolute key correlation $\rho$", ylabel="Exact recovery (%)", ylim=(0, 5.25))
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)
    ax.set_title("B  Exact recovery by key similarity", loc="left", fontweight="bold")


def paired_evidence(ax):
    data = read_json(FOLLOWUP / "evaluation/contrasts.json")["contrasts"]
    for index, name in enumerate(("H1-F", "C6-F")):
        values = data[name]
        for j, sample in enumerate((values, values["replication"]["22"], values["replication"]["33"])):
            y = 5 - (index * 3 + j)
            mean, low, high = (100 * value for value in (sample["diff"], *sample["ci95"]))
            ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], marker="o",
                        markersize=4.3, linewidth=1.3, capsize=2.7, linestyle="none",
                        color=(TEAL, BLUE, ORANGE)[j])
    ax.set_yticks(range(5, -1, -1), [
        "H1-F, seed 11", "seed 22", "seed 33", "C6-F, seed 11", "seed 22", "seed 33",
    ])
    ax.axvline(0, color="#7c8791", linestyle=":", linewidth=0.85)
    ax.set(xlabel="Paired gain in exact recovery (percentage points)", xlim=(-0.2, 5.15))
    ax.set_title("C  Locked contrasts and 95% CIs", loc="left", fontweight="bold")


def failure_stages(ax):
    data = read_json(FOLLOWUP / "evaluation/contrasts.json")["contrasts"]
    diag = read_json(FOLLOWUP / "evaluation/diagnostics.json")
    coverage = diag["A2"]["R_L"]["32"]
    pairs = data["H1-F"]["n"]
    records = [
        data["H1-F"]["proposal_acceptance"]["experimental"],
        data["H1-F"]["proposal_acceptance"]["control"],
        data["C6-F"]["proposal_acceptance"]["control"],
    ]
    palette = ["#d9e3e8", "#809cab", "#e0b294", TEAL]
    labels = ["Candidate omitted", "Wrong set proposed", "Correct set withheld", "Exact recovery"]
    for y, record in enumerate(records):
        proposed = record["pre_threshold_correct"] / pairs
        recovered = record["final_correct"] / pairs
        left = 0.0
        for width, color, label in zip(
                (1 - coverage, coverage - proposed, proposed - recovered, recovered), palette, labels):
            ax.barh(y, 100 * width, left=100 * left, height=0.54, color=color,
                    label=label if y == 0 else None)
            left += width
    ax.set_yticks([0, 1, 2], ["Joint", "Independent", "Locked LS"])
    ax.invert_yaxis()
    ax.set(xlabel="Share of the 50,000 FI2-G2 queries (%)", xlim=(0, 100))
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.66),
              ncol=2, fontsize=6.9, handlelength=1.1)
    ax.set_title("D  Where the recovery attempts end", loc="left", fontweight="bold")


def evidence():
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 5.02), facecolor="white")
    fig.subplots_adjust(left=0.105, right=0.98, top=0.936, bottom=0.255,
                       hspace=0.65, wspace=0.37)
    for axis, draw in zip(axes.flat, (source_accuracy, similarity, paired_evidence, failure_stages)):
        draw(axis)
        axis.set_axisbelow(True)
        axis.grid(axis="x" if draw in (paired_evidence, failure_stages) else "y",
                  color="#dfe6eb", linewidth=0.6)
        axis.tick_params(length=2.5, width=0.7, color=MUTED)
        for spine in axis.spines.values():
            spine.set_color("#abb7bf")
            spine.set_linewidth(0.65)
    fig.savefig(HERE / "attribution_evidence.pdf")
    plt.close(fig)


def confirmation_bounds():
    report = read_json(FOLLOWUP / "evaluation/far_bounds.json")
    configs = {
        name: detail for name, detail in report["configs"].items()
        if detail["family_member"]
    }
    groups = ["G0", "G1", "G2", "G3"]
    peak = [100 * max(config[group]["cp_upper"] for config in configs.values())
            for group in groups]
    fig, ax = plt.subplots(figsize=(3.65, 2.27), facecolor="white")
    fig.subplots_adjust(left=0.18, right=0.96, top=0.90, bottom=0.22)
    ax.bar(groups, peak, color=[BLUE, BLUE, BLUE, TEAL], width=0.52)
    target = 100 * report["target"]
    ax.axhline(target, color=ORANGE, linewidth=1.2, linestyle="--")
    ax.text(3.38, target + 0.0021, "0.1% budget", ha="right",
            va="bottom", color=ORANGE, fontsize=7.7)
    for index, value in enumerate(peak):
        ax.text(index, value + 0.003, f"{value:.4f}%",
                ha="center", va="bottom", color=INK, fontsize=7.6)
    ax.set(xlabel="FI2 query group", ylabel="Max. adjusted upper bound (%)",
           ylim=(0, 0.12), yticks=[0, 0.025, 0.05, 0.075, 0.1])
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=0.55, color="#dfe6eb")
    fig.savefig(HERE / "confirmation_far.pdf")
    plt.close(fig)


def coverage_by_rank():
    diagnostics = read_json(FOLLOWUP / "evaluation/diagnostics.json")["A2"]["R_L"]
    sizes = [8, 16, 32, 64, 128, 1024]
    cover = [100 * diagnostics[str(size)] for size in sizes]
    fig, ax = plt.subplots(figsize=(3.65, 2.23), facecolor="white")
    fig.subplots_adjust(left=0.155, right=0.975, top=0.91, bottom=0.22)
    ax.set_xscale("log", base=2)
    ax.plot(sizes, cover, color=BLUE, linewidth=1.3, marker="o",
            markersize=3.7, clip_on=False)
    ax.scatter([32], [cover[2]], color=TEAL, s=32, zorder=3)
    ax.axvline(32, color=TEAL, linewidth=0.75, linestyle=":")
    ax.annotate("29.28% at L = 32", xy=(32, cover[2]), xytext=(14, 63),
                color=TEAL, fontsize=7.4,
                arrowprops={"arrowstyle": "->", "color": TEAL, "linewidth": 0.75})
    ax.set_xticks(sizes, ["8", "16", "32", "64", "128", "1,024"])
    ax.set(xlabel="Candidate list size, L", ylabel="Both true IDs present (%)",
           xlim=(7, 1410), ylim=(0, 106), yticks=[0, 25, 50, 75, 100])
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=0.55, color="#dfe6eb")
    fig.savefig(HERE / "candidate_coverage.pdf")
    plt.close(fig)


if __name__ == "__main__":
    framework()
    evidence()
    confirmation_bounds()
    coverage_by_rank()
