import csv
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SETS = {
    "calibration": 41345,
    "validation": 19129,
    "news": 7222,
    "gemma": 369,
    "sailor": 369,
}
OOD = ("news", "gemma", "sailor")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if path.resolve().is_relative_to(DATA):
        raise ValueError("Choose an output path outside data")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def integrity():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        expected, rel = line.split("  ", 1)
        if hashlib.sha256((DATA / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Data checksum mismatch: {rel}")


def load(name, model="pho", folder=DATA / "scores"):
    rows = read(folder / f"{name}-{model}.csv")
    if len(rows) != 2 * SETS[name]:
        raise ValueError(f"Wrong sample count for {name}")
    for i, r in enumerate(rows):
        if (
            int(r["pair"]) != i // 2
            or int(r["label"]) != i % 2
            or (i % 2 and r["source_id"] != rows[i - 1]["source_id"])
        ):
            raise ValueError(f"Pair order mismatch at {name}/{model} row {i}")
        r["tokens"] = int(r["tokens"])
        r["label"] = int(r["label"])
        r["score"] = float(r["score"]) if r["score"] else None
        if r["score"] is None:
            if (name, model, r["label"], r["tokens"], r["source_id"]) != (
                "validation",
                "pho",
                0,
                1,
                "32ebb1abcc1c601c",
            ):
                raise ValueError("Unexpected missing score")
        elif not math.isfinite(r["score"]):
            raise ValueError("Nonfinite score")
    return rows


def check_alignment(a, b):
    if len(a) != len(b) or any(
        (x["pair"], x["source_id"], x["label"])
        != (y["pair"], y["source_id"], y["label"])
        for x, y in zip(a, b)
    ):
        raise ValueError("Unpaired detector records")
