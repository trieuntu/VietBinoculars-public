import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .data import DATA, OOD, integrity, load, read, write
from .metrics import CUTS, classify, roc
from .replay import capybara
from .robustness import DETECTORS, GENERATORS, GRID

BLUE = "steelblue"
RED = "indianred"
NAMES = {
    "pho": "VietBinoculars",
    "falcon": "Binoculars",
    "closest": "Closest Point",
    "youden": "Youden’s J",
    "low_fpr": "0.06% FPR",
}
TITLES = {
    "news": "Gemma · news",
    "gemma": "Gemma · literature",
    "sailor": "Sailor · literature",
}
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.prop_cycle": plt.cycler(color=[BLUE, RED, "darkorange", "seagreen"]),
    }
)


def save(out, n):
    path = out / "figures" / f"figure{n:02d}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close()


def heat(ax, values, cols, rows, title, fmt=".3f", signed=False):
    a = np.asarray(values)
    ax.imshow(
        a,
        aspect="auto",
        cmap="RdBu" if signed else "Blues",
        vmin=-1 if signed else 0,
        vmax=1 if fmt else a.max(),
    )
    ax.set(
        xticks=range(len(cols)),
        xticklabels=cols,
        yticks=range(len(rows)),
        yticklabels=rows,
        title=title,
    )
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            format(v, fmt),
            ha="center",
            va="center",
            color="white" if abs(v) > 0.58 * (1 if fmt else a.max()) else "black",
        )


def method(out, folder):
    q = np.linspace(0.001, 0.999, 999)
    x, y = -np.log(q), -np.log(1 - q)
    _, ax = plt.subplots(figsize=(6, 3))
    ax.plot(q, x, color="mediumvioletred", label="Observed token")
    ax.plot(q, q * x + (1 - q) * y, "--", color=BLUE, label="Matched distributions")
    ax.plot(q, (1 - q) * x + q * y, "-.", color=RED, label="Swapped probabilities")
    ax.scatter(0.5, np.log(2), color="black")
    ax.set(xlabel="Probability of observed token", ylabel="Surprisal (nats)")
    ax.legend()
    save(out, 1)
    rows = load("calibration", folder=folder)
    points = list(roc([r["label"] for r in rows], [r["score"] for r in rows]))
    _, x, y = zip(*points)
    _, ax = plt.subplots(figsize=(5, 4))
    ax.plot(x, y)
    for name, cut in CUTS.items():
        _, u, v = max(p for p in points if p[0] <= cut)
        ax.scatter(u, v, label=NAMES[name])
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    save(out, 2)
    _, axes = plt.subplots(1, 3, figsize=(9, 2.4), layout="constrained")
    for ax, row in zip(axes, read(out / "table2_in_domain.csv")[3:], strict=True):
        matrix = np.array([int(row[k]) for k in ("tn", "fp", "fn", "tp")]).reshape(2, 2)
        heat(ax, matrix, ["Human", "AI"], ["Human", "AI"], NAMES[row["rule"]], "")
        ax.set(xlabel="Predicted", ylabel="Actual")
    save(out, 3)


def lengths(out, folder):
    results = []
    _, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    for ax, name in zip(axes, OOD):
        series = {}
        for d in DETECTORS:
            series[d] = {}
            for r in load(name, d, folder):
                series[d].setdefault((r["tokens"], r["label"]), r["score"])
        keys = sorted(series["pho"].keys() & series["falcon"].keys())
        tokens = [k[0] for k in keys]
        edges = np.quantile(tokens, np.linspace(0, 1, 11))
        bins = np.searchsorted(edges[1:-1], tokens)
        x = (edges[1:] + edges[:-1]) / 2
        for (d, cut), color in zip(DETECTORS.items(), [BLUE, RED]):
            stats = []
            for i, mid in enumerate(x):
                group = [k for k, b in zip(keys, bins) if b == i]
                metrics = classify(
                    [k[1] for k in group], [int(series[d][k] <= cut) for k in group]
                )
                stats.append(metrics)
                results.append(
                    dict(dataset=name, detector=d, decile=i + 1, mid=mid, **metrics)
                )
            for field, style in (("accuracy", "o-"), ("macro_f1", "s--")):
                ax.plot(
                    x,
                    [s[field] for s in stats],
                    style,
                    color=color,
                    ms=3,
                    label=NAMES[d] + " " + field.replace("_", " "),
                )
        ax.set(
            title=f"{TITLES[name]} (n={len(keys)})", xlabel="Tokens", ylim=(-0.05, 1.05)
        )
    axes[0].legend(fontsize=7)
    write(out / "length_bins.csv", results)
    save(out, 4)


def comparisons(out, folder):
    entries = read(out / "figure5_auc.csv")
    _, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, name in zip(axes, OOD):
        data = {r["method"]: float(r["auc"]) for r in entries if r["dataset"] == name}
        ax.barh(
            [NAMES.get(k, k) for k in data],
            list(data.values()),
            color=[BLUE if k == "pho" else "slategray" for k in data],
        )
        ax.set(title=TITLES[name], xlabel="AUROC", xlim=(0, 1))
    save(out, 5)
    rows, flags = capybara(folder)
    order = (
        "RadarTester",
        "DetectGPT",
        "GPTZero",
        "Ghostbuster",
        "closest",
        "youden",
        "low_fpr",
    )
    labels = ["VietBinoculars\n(" + NAMES[k] + ")" if k in CUTS else k for k in order]
    counts = [sum(flags[k]) for k in order]
    _, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    bars = ax.bar(
        range(len(order)),
        [100 * n / len(rows) for n in counts],
        color=[BLUE] * 4 + [RED] * 3,
    )
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set(
        ylim=(0, 100),
        ylabel="Detection rate (%)",
        xticks=range(8),
        xticklabels=labels + ["Turnitin"],
    )
    ax.text(7, 3, "Not supported", ha="center")
    ax.set_xlim(-0.6, 7.6)
    save(out, 6)
    _, (ax, bx) = plt.subplots(
        1, 2, figsize=(10, 7), layout="constrained", sharey=True, width_ratios=[1, 1.7]
    )
    lengths = [int(r["tokens"]) for r in rows]
    bars = ax.barh([r["model"] for r in rows], lengths)
    ax.bar_label(bars, padding=3)
    ax.set(
        xlabel="Length (BPE tokens)",
        title="(a) Passage length",
        xlim=(0, max(lengths) * 1.17),
    )
    matrix = np.array([flags[k] for k in order]).T
    bx.imshow(
        matrix,
        aspect="auto",
        cmap=matplotlib.colors.ListedColormap(["#edf0f2", "#208575"]),
        vmin=0,
        vmax=1,
        origin="lower",
    )
    for (i, j), v in np.ndenumerate(matrix):
        bx.text(
            j,
            i,
            "✓" if v else "–",
            va="center",
            ha="center",
            color="white" if v else "slategray",
        )
    labels = [
        "Radar-\nTester",
        "Detect-\nGPT",
        "GPTZero",
        "Ghost-\nbuster",
        "VB\nClosest",
        "VB\nYouden",
        "VB\n0.06%",
    ]
    bx.set_xticks(
        range(len(labels)),
        [
            f"{label}\n({n}/{len(rows)})"
            for label, n in zip(labels, counts, strict=True)
        ],
    )
    bx.set_xticks(np.arange(0.5, len(order) - 1), minor=True)
    bx.set_yticks(np.arange(0.5, len(rows) - 1), minor=True)
    bx.grid(which="minor", color="white", linewidth=1)
    bx.tick_params(which="both", length=0)
    bx.set(
        title="(b) Per-model detection outcomes",
        xlabel="VB = VietBinoculars     ✓ Flagged as AI     – Not flagged",
    )
    save(out, 12)


def robustness(out):
    grid = read(out / "decoding_grid.csv")
    rewrites = read(out / "table5_rewriting.csv")
    _, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained")
    for row, (gen, title) in zip(axes, GENERATORS.items()):
        a, b = [
            np.array(
                [
                    float(r["auc"])
                    for r in grid
                    if r["generator"] == gen and r["detector"] == d
                ]
            ).reshape(4, 4)
            for d in DETECTORS
        ]
        for ax, z, name in zip(
            row, (a, b, a - b), ("VietBinoculars", "Binoculars", "Difference")
        ):
            heat(
                ax,
                z,
                [p for _, p in GRID[:4]],
                [t for t, _ in GRID[::4]],
                name,
                signed=name == "Difference",
            )
            if gen != "sailor-14b":
                ax.add_patch(
                    plt.Rectangle(
                        (2.5, 0.5),
                        1,
                        1,
                        edgecolor="darkorange",
                        fill=False,
                        linewidth=2,
                    )
                )
            ax.set_xlabel("Top p")
        row[0].set_ylabel(title + "\nTemperature")
    axes[0, 1].figure.suptitle(
        "AUROC by decoding setting (orange outlines indicate greedy controls)"
    )
    save(out, 7)
    _, ax = plt.subplots(figsize=(10, 3))
    ax.set(xlim=(0, 10), ylim=(0, 3))
    ax.axis("off")

    def node(x, y, label, fill):
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=.65", facecolor=fill, edgecolor=BLUE),
        )

    def arrow(x0, y0, x1, y1):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", color=BLUE),
        )

    node(1, 1.5, "Original AI text", "aliceblue")
    for y, action, result in [
        (2.55, "Paraphrase", "Single paraphrase"),
        (1.5, "Independent paraphrase", "Intermediate text"),
        (0.45, "Humanize", "Human-style rewrite"),
    ]:
        node(3.7, y, action, "whitesmoke")
        node(6.2, y, result, "aliceblue")
        arrow(1.85, 1.5, 2.42 if y == 1.5 else 3, y)
        arrow(4.97 if y == 1.5 else 4.44, y, 5.18, y)
    node(8.95, 1.5, "Double paraphrase", "aliceblue")
    arrow(7.1, 1.5, 7.93, 1.5)
    ax.text(7.53, 1.85, "Paraphrase again", ha="center", fontsize=8)
    save(out, 8)
    _, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained", sharey=True)
    for ax, (gen, title) in zip(axes, GENERATORS.items()):
        for d, offset in zip(DETECTORS, (-0.2, 0.2)):
            delta = [
                float(r["change_pp"])
                for r in rewrites
                if r["generator"] == gen and r["detector"] == d
            ][1:]
            ax.bar(np.arange(3) + offset, delta, width=0.4, label=NAMES[d])
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xticks(range(3), ["Single", "Double", "Human-style"])
        ax.set_title(title)
    axes[0].set_ylabel("AUROC change (percentage points)")
    axes[0].legend()
    save(out, 9)


def distributions(out, folder):
    _, axes = plt.subplots(1, 5, figsize=(13, 2.7), layout="constrained")
    for ax, name in zip(axes, ("calibration", "validation", "news", "sailor", "gemma")):
        rows = load(name, folder=folder)
        for i, label in enumerate(("Human", "AI")):
            v = [r["tokens"] for r in rows[i::2]]
            ax.hist(
                v,
                bins=np.arange(0, 801, 20),
                weights=np.ones(len(v)) / len(v),
                alpha=0.65,
                label=label,
            )
        ax.set(title=TITLES.get(name, name.capitalize()), xlabel="Tokens")
    axes[0].set_ylabel("Probability per bin")
    axes[0].legend()
    save(out, 10)
    rows = load("news", folder=folder)
    _, ax = plt.subplots(figsize=(7, 4))
    for i, label in enumerate(("Human", "AI")):
        ax.scatter(
            [r["tokens"] for r in rows[i::2]],
            [r["score"] for r in rows[i::2]],
            s=2,
            alpha=0.35,
            label=label,
            rasterized=True,
        )
    for (name, t), style in zip(CUTS.items(), ("--", ":", "-.")):
        ax.axhline(t, color="black", ls=style, label=NAMES[name])
    ax.set(xlabel="Tokens", ylabel="VietBinoculars score")
    ax.legend(ncol=2)
    save(out, 11)
    lat = read(
        (DATA if folder.resolve() == (DATA / "scores").resolve() else folder)
        / "runtime.csv"
    )
    x, y = [np.array([float(r[k]) for r in lat]) for k in ("num_tokens", "latency_ms")]
    _, ax = plt.subplots(figsize=(6, 3))
    ax.scatter(x, y, alpha=0.6, s=12)
    ax.plot(np.sort(x), np.polyval(np.polyfit(x, y, 1), np.sort(x)), "--")
    ax.set(xlabel="Tokens", ylabel="Batch time per sample (ms)")
    save(out, 13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--scores", type=Path, default=DATA / "scores")
    args = parser.parse_args()
    integrity()
    method(args.out, args.scores)
    lengths(args.out, args.scores)
    comparisons(args.out, args.scores)
    robustness(args.out)
    distributions(args.out, args.scores)
