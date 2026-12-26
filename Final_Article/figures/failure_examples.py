import sys

from build_evidence_figures import (
    BLUE, HERE, INK, MUTED, ORIGINAL, PROJECT, TEAL,
    format_set, image_for_job, np, plt,
)

sys.path.insert(0, str(PROJECT / "src"))
from prc_ss import transforms


PANELS = (
    (4, "A   Candidate omitted"),
    (1483, "B   Wrong pair accepted"),
    (188, "C   Correct pair withheld"),
    (398, "D   Exact recovery"),
)


def display_set(ids):
    return format_set(ids) if any(key >= 0 for key in ids) else "Empty set"


def read_examples():
    directory = ORIGINAL / "data/manifests"
    jobs = np.load(directory / "decode_jobs.npy", mmap_mode="r")
    with np.load(directory / "queries_FI_G2.npz") as manifest:
        rows = [np.flatnonzero(manifest["pair"] == pair).item() for pair, _ in PANELS]
        source_a = manifest["job_a"][rows]
        source_b = manifest["job_b"][rows]
        truth = np.column_stack((manifest["id1"][rows], manifest["id2"][rows]))
        ratios = manifest["alpha"][rows]
        transform_ids = manifest["t"][rows]
    with np.load(ORIGINAL / "results/predictions/FI_J_s11.npz") as archive:
        candidates = archive["G2_cand"][rows].tolist()
        proposals = archive["G2_pre_ids"][rows]
        scores = archive["G2_score"][rows, 0]
        outputs = archive["G2_out"][rows]
        threshold = float(archive["tau"])
    examples = []
    for i, (pair, heading) in enumerate(PANELS):
        if ratios[i] != 0.5 or transforms.TRANSFORMS[transform_ids[i]] != "jpeg80":
            raise ValueError(f"Unexpected condition for pair {pair}")
        if not np.array_equal(jobs[[source_a[i], source_b[i]], 1], truth[i]):
            raise ValueError(f"Inconsistent source keys for pair {pair}")
        a = image_for_job(jobs, source_a[i])
        b = image_for_job(jobs, source_b[i])
        query = transforms.apply(transforms.mix(a, b, float(ratios[i])), transform_ids[i])
        ranks = [str(candidates[i].index(k) + 1) if k in candidates[i] else ">32"
                 for k in truth[i]]
        score = float(scores[i])
        labels = [
            f"{pair:,}",
            f"{truth[i, 0]}, {truth[i, 1]}",
            ", ".join(ranks),
            display_set(proposals[i]),
            f"{score:.4f}".replace("-", "−"),
            display_set(outputs[i]),
        ]
        examples.append((heading, a, b, query, labels))
        print(pair, " | ".join(labels), f"threshold {threshold:.6f}")
    return examples


def draw_figure():
    examples = read_examples()
    width, height = 550, 190
    stub = 78
    pitch = (width - stub) / len(examples)
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    canvas.set_axis_off()

    def thumbnail(pixels, x, y, size):
        box = [x / width, 1 - (y + size) / height, size / width, size / height]
        tile = fig.add_axes(box)
        tile.imshow(pixels, interpolation="antialiased")
        tile.set_axis_off()

    def label(x, y, value, color=INK, bold=False, align="center"):
        canvas.text(x, y, value, fontsize=8.25, color=color, ha=align, va="center",
                    fontweight="bold" if bold else "normal")

    label(1, 35, "Sources A, B", BLUE, True, "left")
    label(1, 48, "top to bottom", MUTED, False, "left")
    label(1, 69, "Blend at right", BLUE, True, "left")
    labels = ("FI pair", "Key A, key B", "Rank A, rank B", "Proposed set", "Log score", "Returned set")
    row_y = [103, 118, 133, 148, 163, 181]
    for y, text in zip(row_y, labels):
        label(1, y, text, BLUE, True, "left")
    for y in (93, 171.5):
        canvas.plot([0, width], [y, y], linewidth=0.65, color="#aebec8")
    for col, (heading, a, b, query, values) in enumerate(examples):
        middle = stub + (col + 0.5) * pitch
        accent = TEAL if col == 3 else INK
        label(middle, 7, heading, accent, True)
        thumbnail(a, middle - 54, 16, 35)
        thumbnail(b, middle - 54, 53, 35)
        thumbnail(query, middle - 18, 16, 72)
        for y, value in zip(row_y, values):
            final = y == row_y[-1]
            label(middle, y, value, accent if final else INK, final)
    fig.savefig(HERE / "failure_examples.pdf", dpi=225)
    plt.close(fig)


if __name__ == "__main__":
    draw_figure()
