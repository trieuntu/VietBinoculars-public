from collections import defaultdict
from itertools import product
from math import isfinite
from statistics import mean

from .data import read, write
from .metrics import CUTS, FALCON, auc, classify

GENERATORS = {
    "sailor-8b": "Sailor2-8B-Chat",
    "sailor-14b": "Sailor2-14B-Chat",
    "gemma-12b": "gemma-3-12b-it",
}
VARIANTS = ("AI_text", "AI_paraphrase_1", "AI_paraphrase_2", "AI_humanized")
GRID = tuple(product(("0.7", "1.0", "1.2", "1.5"), ("0.65", "0.8", "0.95", "1.0")))
DETECTORS = {"pho": CUTS["youden"], "falcon": FALCON}


def conditions():
    for key, model in GENERATORS.items():
        for t, p in GRID:
            yield (
                (key, t, p, "AI_text"),
                "sampling",
                f"Vietnamese_literature_VuTrongPhung-{model}_t_{t}_top-p_{p}.jsonl",
            )
        for variant in VARIANTS:
            yield (
                (key, "", "", variant),
                "rewriting",
                f"augmented_stage1_2_3_random_prompt_{model}.jsonl",
            )


def grouped(folder):
    groups = defaultdict(list)
    excluded = defaultdict(set)
    for detector in DETECTORS:
        for r in read(folder / f"robustness-{detector}.csv"):
            gen, t, p, v = (
                r[k] for k in ("generator", "temperature", "top_p", "variant")
            )
            group = groups[gen, t, p, v, detector]
            i = int(r["pair"])
            if i != len(group):
                raise ValueError("Invalid pair order")
            pair = tuple(float(r[k]) if r[k] else None for k in ("human", "ai"))
            if not all(x is not None and isfinite(x) for x in pair):
                if t or any(x is not None and not isfinite(x) for x in pair):
                    raise ValueError("Invalid score")
                excluded[gen].add(i)
            group.append(pair)
    expected = {(*key, d) for key, _, _ in conditions() for d in DETECTORS}
    if set(groups) != expected or any(len(rows) != 369 for rows in groups.values()):
        raise ValueError("Expected 369 pairs per condition and detector")
    return groups, excluded


def robustness(out, folder):
    groups, excluded = grouped(folder)
    cells = []
    summary = []
    rewrites = []
    for gen in GENERATORS:
        for d, tau in DETECTORS.items():
            results = []
            for t, p in GRID:
                scores = [s for pair in groups[gen, t, p, "AI_text", d] for s in pair]
                labels = [0, 1] * 369
                f1 = classify(labels, [int(x < tau) for x in scores])["binary_f1"]
                results.append(
                    dict(
                        generator=gen,
                        detector=d,
                        temperature=t,
                        top_p=p,
                        auc=auc(labels, scores),
                        f1=f1,
                    )
                )
            cells.extend(results)
            ref = results[GRID.index(("1.0", "1.0"))]
            row = dict(generator=gen, detector=d, reference=ref["auc"])
            for field in ("auc", "f1"):
                values = [r[field] for r in results]
                row[field + "_mean"] = mean(values)
                row[field + "_min"] = min(values)
            summary.append(row)
            for v in VARIANTS:
                scores = [
                    s
                    for i, pair in enumerate(groups[gen, "", "", v, d])
                    if i not in excluded[gen]
                    for s in pair
                ]
                n = len(scores) // 2
                value = auc([0, 1] * n, scores)
                if v == "AI_text":
                    original = value
                rewrites.append(
                    dict(
                        generator=gen,
                        detector=d,
                        variant=v,
                        pairs=n,
                        auc=value,
                        change_pp=100 * (value - original),
                    )
                )
    write(out / "decoding_grid.csv", cells)
    write(out / "table4_decoding.csv", summary)
    write(out / "table5_rewriting.csv", rewrites)
