from collections import Counter
from math import erfc, isfinite, sqrt
from statistics import NormalDist

FALCON = 0.9015310749276843
CUTS = {"youden": 0.8607142567634583, "closest": 0.8728813529014587, "low_fpr": 0.7023}


def roc(labels, scores):
    counts = {}
    for label, score in zip(labels, scores, strict=True):
        if label not in (0, 1) or not isfinite(score):
            raise ValueError("ROC needs finite scores and 0/1 labels")
        counts.setdefault(score, [0, 0])[label] += 1
    neg, pos = map(sum, zip(*counts.values())) if counts else (0, 0)
    if not pos or not neg:
        raise ValueError("ROC needs both classes")
    fp = tp = 0
    yield float("-inf"), 0.0, 0.0
    for score, (h, a) in sorted(counts.items()):
        fp += h
        tp += a
        yield score, fp / neg, tp / pos


def auc(labels, scores):
    prev_x = prev_y = area = 0.0
    for _, x, y in roc(labels, scores):
        area += (x - prev_x) * (prev_y + y) / 2
        prev_x, prev_y = x, y
    return area


def calibrate(labels, scores):
    points = list(roc(labels, scores))
    return {
        "youden": max(points, key=lambda p: p[2] - p[1])[0],
        "closest": min(points, key=lambda p: p[1] ** 2 + (1 - p[2]) ** 2)[0],
        "low_fpr": max((p for p in points if p[1] <= 0.0006), key=lambda p: p[2])[0],
    }


def wilson(correct, n):
    z = NormalDist().inv_cdf(0.975)
    p = correct / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, center - margin), min(1, center + margin)


def classify(labels, predictions):
    counts = Counter(zip(labels, predictions, strict=True))
    tn, fp, fn, tp = [counts[k] for k in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    n = tn + fp + fn + tp
    if not n or n != sum(counts.values()):
        raise ValueError("Empty input or nonbinary label")

    def ratio(a, b):
        return a / b if b else 0.0

    human = ratio(2 * tn, 2 * tn + fn + fp)
    ai = ratio(2 * tp, 2 * tp + fp + fn)
    lo, hi = wilson(tn + tp, n)
    return dict(
        n=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=(tn + tp) / n,
        ci_low=lo,
        ci_high=hi,
        macro_f1=1.0 if tn == n or tp == n else (human + ai) / 2,
        binary_f1=ai,
        fpr=ratio(fp, fp + tn) if fp + tn else None,
        tpr=ratio(tp, tp + fn) if tp + fn else None,
        macro_precision=(ratio(tn, tn + fn) + ratio(tp, tp + fp)) / 2,
        macro_recall=(ratio(tn, tn + fp) + ratio(tp, tp + fn)) / 2,
        weighted_precision=(
            ratio(tn, tn + fn) * (tn + fp) + ratio(tp, tp + fp) * (tp + fn)
        )
        / n,
        weighted_recall=(tn + tp) / n,
        weighted_f1=(human * (tn + fp) + ai * (tp + fn)) / n,
        human_precision=ratio(tn, tn + fn),
        ai_precision=ratio(tp, tp + fp),
        human_recall=ratio(tn, tn + fp),
        human_f1=human,
    )


def paired(labels, predicted, baseline):
    b = c = 0
    for y, a, f in zip(labels, predicted, baseline, strict=True):
        b += int(a == y and f != y)
        c += int(a != y and f == y)
    statistic = max(0, abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return dict(
        pho_only_correct=b,
        falcon_only_correct=c,
        chi2=statistic,
        p_value=erfc(sqrt(statistic / 2)) or "<1e-300",
    )
