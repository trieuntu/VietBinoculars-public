import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import quote

from .data import DATA, integrity, load, write
from .metrics import CUTS, classify

ARCHIVES = json.loads((DATA / "archives.json").read_text())
PROVENANCE = json.loads((DATA / "provenance.json").read_text())


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Archive checksum mismatch: {path}")


def archive(root, key, name, download=False):
    spec = ARCHIVES[key]
    digest = spec["files"][name]
    path = root / key / name
    if not path.exists() and download:
        url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{quote(name)}"
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        try:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "600",
                    "-o",
                    str(part),
                    url,
                ],
                check=True,
            )
            verify(part, digest)
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    else:
        verify(path, digest)
    return path


def records(root, name):
    import pyarrow.parquet as pq

    spec = PROVENANCE[f"scores/{name}-pho.csv"]
    path = archive(root, spec["archive"], spec["file"])
    (col,) = [c for c in pq.read_schema(path).names if "generated_text" in c]
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=512, columns=["id", "text", col]
    ):
        for row in batch.to_pylist():
            yield row["id"], row["text"], row[col]


def audit(root, out):
    sets = {}
    summary = []
    sensitivity = []
    for name in ("calibration", "validation", "news"):
        rows = load(name)
        seen = set().union(*sets.values())
        unique = set()
        kept = []
        for i, (key, text, _) in enumerate(records(root, name)):
            if rows[2 * i]["source_id"] != key:
                raise ValueError("Different source order")
            digest = hashlib.sha256(text.encode()).digest()
            if digest not in seen and digest not in unique:
                kept.extend(rows[2 * i : 2 * i + 2])
            unique.add(digest)
        if len(rows) != 2 * (i + 1):
            raise ValueError("Source count mismatch")
        summary.append(
            dict(
                dataset=name,
                pairs=i + 1,
                distinct=len(unique),
                kept_pairs=len(kept) // 2,
                shared_calibration=len(unique & sets["calibration"])
                if "calibration" in sets
                else None,
                shared_validation=len(unique & sets["validation"])
                if "validation" in sets
                else None,
            )
        )
        sets[name] = unique
        valid = [r for r in kept if r["score"] is not None]
        for rule, tau in CUTS.items():
            result = classify(
                [r["label"] for r in valid], [int(r["score"] <= tau) for r in valid]
            )
            sensitivity.append(dict(dataset=name, rule=rule, **result))
    write(out / "overlap.csv", summary)
    write(out / "unique_finite.csv", sensitivity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fetch", "verify", "audit"))
    parser.add_argument("--root", type=Path, default=Path("archives"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--only", choices=ARCHIVES)
    args = parser.parse_args()
    integrity()
    if args.action == "audit":
        if args.only:
            parser.error("audit uses the news archive")
        audit(args.root, args.out)
    else:
        for key, spec in ARCHIVES.items():
            if args.only and args.only != key:
                continue
            for name in spec["files"]:
                archive(args.root, key, name, args.action == "fetch")
            print(key, len(spec["files"]), "files verified")
