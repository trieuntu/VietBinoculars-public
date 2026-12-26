import argparse
import statistics as st
from pathlib import Path

from .data import DATA, OOD, SETS, check_alignment, integrity, load, read, write
from .metrics import CUTS, FALCON, auc, calibrate, classify, paired
from .robustness import robustness


def baseline_aucs(out, ablation):
    rows = read(DATA / "scores/baselines-news.csv")
    results = []
    for r in read(DATA / "reported/figure5.csv"):
        name = r["method"]
        for dataset in OOD:
            if r[dataset]:
                value = float(r[dataset])
                source = "reported"
            else:
                sample = [(int(x["label"]), -float(x[name])) for x in rows if x[name]]
                value = auc(*zip(*sample))
                source = "archived scores"
            results.append(dict(method=name, dataset=dataset, auc=value, source=source))
    for row in ablation:
        for model in ("pho", "falcon"):
            results.append(
                dict(
                    method=model,
                    dataset=row["dataset"],
                    auc=row[model],
                    source="scores",
                )
            )
    write(out / "figure5_auc.csv", results)


def capybara(folder=DATA / "scores"):
    rows = read(DATA / "capybara.csv")
    if folder.resolve() != (DATA / "scores").resolve():
        fresh = read(folder / "capybara.csv")
        for old, new in zip(rows, fresh, strict=True):
            if (old["passage"], old["model"]) != (new["passage"], new["model"]):
                raise ValueError("Capybara order mismatch")
            old.update(new)
    flags = {
        k: [int(r[k]) for r in rows]
        for k in ("RadarTester", "DetectGPT", "GPTZero", "Ghostbuster")
    }
    for k, t in CUTS.items():
        flags[k] = [int(float(r["score"]) < t) for r in rows]
    return rows, flags


def length_stats(name, rows):
    for label in [0, 1]:
        v = [r["tokens"] for r in rows if r["label"] == label]
        q1, mid, q3 = st.quantiles(v, n=4, method="inclusive")
        yield dict(
            dataset=name,
            label=label,
            n=len(v),
            mean=st.mean(v),
            sd=st.stdev(v),
            q1=q1,
            median=mid,
            q3=q3,
        )


def replay(out, folder=DATA / "scores"):
    lengths = []
    metrics = []
    comparison = []
    ablation = []
    ties = []
    recalibrated = []
    for name in SETS:
        rows = load(name, folder=folder)
        y = [r["label"] for r in rows]
        scores = [r["score"] for r in rows]
        lengths.extend(length_stats(name, rows))
        if name == "calibration":
            opt = calibrate(y, scores)
            write(
                out / "calibration.csv",
                [
                    dict(rule=k, roc_threshold=t, replay_threshold=CUTS[k])
                    for k, t in opt.items()
                ],
            )
        if name in OOD:
            values = {"dataset": name, "pho": auc(y, scores)}
            for model in ("falcon", "qwen"):
                other = load(name, model, folder)
                check_alignment(rows, other)
                values[model] = auc(y, [r["score"] for r in other])
                if model == "falcon":
                    base = [int(r["score"] <= FALCON) for r in other]
            ablation.append(values)
        for rule, tau in CUTS.items():
            pred = [int(s is not None and s <= tau) for s in scores]
            if name != "calibration":
                fresh = [int(s is not None and s <= opt[rule]) for s in scores]
                recalibrated.append(
                    dict(
                        dataset=name,
                        rule=rule,
                        threshold=opt[rule],
                        **classify(y, fresh),
                    )
                )
            meta = dict(dataset=name, rule=rule, threshold=tau)
            result = dict(**meta, **classify(y, pred))
            if name in OOD:
                result.update(paired(y, pred, base))
                comparison.append(result)
            else:
                metrics.append(result)
            valid = [
                (label, int(s < tau)) for label, s in zip(y, scores) if s is not None
            ]
            ties.append(
                dict(
                    **meta,
                    ties=scores.count(tau),
                    missing=scores.count(None),
                    **classify(*zip(*valid)),
                )
            )
    write(out / "table1_lengths.csv", lengths)
    write(out / "table2_in_domain.csv", metrics)
    write(out / "table3_out_of_domain.csv", comparison)
    write(out / "table7_ablation.csv", ablation)
    write(out / "strict_finite_only.csv", ties)
    write(out / "recalibrated.csv", recalibrated)
    baseline_aucs(out, ablation)
    rows, flags = capybara(folder)
    write(
        out / "capybara_rates.csv",
        [
            dict(method=k, detected=sum(v), total=len(v), rate=sum(v) / len(v))
            for k, v in flags.items()
        ],
    )
    lat = read(
        (DATA if folder.resolve() == (DATA / "scores").resolve() else folder)
        / "runtime.csv"
    )
    ms = [float(r["latency_ms"]) for r in lat]
    write(
        out / "runtime_summary.csv",
        [
            dict(
                n=len(ms),
                mean_ms=st.mean(ms),
                median_ms=st.median(ms),
                sd_ms=st.stdev(ms),
                samples_per_second=1000 / st.mean(ms),
                tokens_per_second=st.mean(float(r["tokens_per_sec"]) for r in lat),
                min_ms=min(ms),
                max_ms=max(ms),
                slope=st.linear_regression(
                    [int(r["num_tokens"]) for r in lat], ms
                ).slope,
            )
        ],
    )
    robustness(out, folder)
    print("Dataset                   Rule         TP   FP   TN   FN     Acc   Macro F1")
    for r in metrics + comparison:
        print(
            f"{r['dataset']:25} {r['rule']:9} {r['tp']:5} {r['fp']:4} {r['tn']:5} {r['fn']:5}  {r['accuracy']:.4f}   {r['macro_f1']:.4f}"
        )
    print("Capybara:", ", ".join(f"{k} {sum(v)}/{len(v)}" for k, v in flags.items()))
    print("See strict_finite_only.csv for ties and missing observations.")
    print(f"Results written to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Recompute VietBinoculars results")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument(
        "--scores",
        type=Path,
        default=DATA / "scores",
        help="Directory containing all inference outputs",
    )
    args = p.parse_args()
    integrity()
    replay(args.out, args.scores)
