import argparse
import json
import math
import time
from itertools import islice
from pathlib import Path

from .archives import archive, records
from .data import DATA, OOD, SETS, integrity, load, read, write
from .robustness import conditions

MODELS = {
    "pho": (
        ("vinai/PhoGPT-4B", "e5dd0ad1a5eed58e077c1b799f1d54790b40a507"),
        ("vinai/PhoGPT-4B-Chat", "3b11fad96d853b78f2fecc76f13aedb381b02d5a"),
    ),
    "falcon": (
        ("tiiuae/falcon-7b", "ec89142b67d748a1865ea4451372db8313ada0d8"),
        ("tiiuae/falcon-7b-instruct", "8782b5c5d8c9290412416618f36a133653e85285"),
    ),
    "qwen": (
        ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
        ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    ),
}


def score_ratio(observer, performer, ids, mask, pad_id):
    from torch.nn.functional import cross_entropy

    if observer.shape != performer.shape or observer.shape[:2] != ids.shape:
        raise ValueError("Incompatible token or vocabulary dimensions")
    ce = cross_entropy(
        performer[:, :-1].contiguous().transpose(1, 2), ids[:, 1:], reduction="none"
    )
    shifted = mask[:, 1:]
    surprisal = (ce * shifted).sum(1) / shifted.sum(1)
    expected = cross_entropy(
        performer.flatten(0, 1), observer.softmax(-1).flatten(0, 1), reduction="none"
    ).view_as(ids)
    valid = ids.ne(pad_id)
    entropy = (expected * valid).sum(1) / valid.sum(1)
    return surprisal.float() / entropy.float()


def tokenizer(detector):
    from transformers import AutoTokenizer

    model, revision = MODELS[detector][0]
    tok = AutoTokenizer.from_pretrained(
        model, revision=revision, padding_side="right", truncation_side="right"
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def batches(rows, size):
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


def encode(tok, texts, limit=768):
    return tok(
        texts,
        truncation=True,
        max_length=limit,
        return_token_type_ids=False,
        padding=False,
    )


def calibration_plan():
    for row in read(DATA / "calibration_shards.csv"):
        yield int(row["pairs"]), int(row["max_tokens"]), int(row["batch_pairs"])


def length_audit(root, out, tok):
    summary = []
    for name in SETS:
        archive_rows = load(name)
        cursor = shorter = other = 0
        for batch in batches(records(root, name), 128):
            ids = encode(tok, [s for _, h, a in batch for s in (h, a)])["input_ids"]
            for tokens in ids:
                target = archive_rows[cursor]["tokens"]
                cursor += 1
                if target == 512 and len(tokens) > 512:
                    shorter += 1
                elif len(tokens) != target:
                    other += 1
        if cursor != len(archive_rows):
            raise ValueError("Different source count")
        summary.append(
            dict(
                dataset=name,
                passages=cursor,
                shortened_to_512=shorter,
                other_mismatch=other,
            )
        )
        print(summary[-1])
    write(out / "token_audit.csv", summary)


class Detector:
    def __init__(self, detector, trust):
        import torch
        from transformers import AutoModelForCausalLM

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = tokenizer(detector)
        self.models = []
        for model, revision in MODELS[detector]:
            lm = AutoModelForCausalLM.from_pretrained(
                model,
                revision=revision,
                trust_remote_code=trust and detector == "pho",
                torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            )
            self.models.append(lm.eval().to(self.device))

    def score(self, texts, limit=768):
        import torch

        data = encode(self.tok, texts, limit)
        sizes = [len(ids) for ids in data["input_ids"]]
        if max(sizes) < 2:
            return [(n, None) for n in sizes]
        batch = self.tok.pad(data, padding=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            p, q = [m(**batch, use_cache=False).logits for m in self.models]
            values = score_ratio(
                p, q, batch.input_ids, batch.attention_mask, self.tok.pad_token_id
            ).tolist()
        if any(not math.isfinite(s) and n >= 2 for s, n in zip(values, sizes)):
            raise ValueError("Nonfinite model output")
        return [(n, s if n >= 2 else None) for n, s in zip(sizes, values)]


def paired_scores(model, rows, size, limit=768, start=0):
    for batch in batches(enumerate(rows, start), size):
        texts = [row[k] for k in (1, 2) for _, row in batch]
        values = model.score(texts, limit)
        for j, (i, (key, _, _)) in enumerate(batch):
            yield i, key, values[j], values[j + len(batch)]


def calibration_scores(model, rows, batch=None, uniform=False):
    rows = iter(rows)
    start = 0
    for count, limit, size in calibration_plan():
        yield from paired_scores(
            model, islice(rows, count), batch or size, 768 if uniform else limit, start
        )
        start += count
    if start != SETS["calibration"] or next(rows, None) is not None:
        raise ValueError("Calibration shard count mismatch")


def main_scores(model, args):
    for name in SETS if args.detector == "pho" else OOD:
        reference = load(name, args.detector)
        source = records(args.root, name)
        if name == "calibration":
            results = calibration_scores(model, source, args.batch, args.uniform)
        else:
            results = paired_scores(model, source, args.batch or 10)
        rows = []
        for i, key, h, a in results:
            if reference[i * 2]["source_id"] != key:
                raise ValueError("Different source order")
            for label, (tokens, score) in enumerate((h, a)):
                rows.append(
                    dict(pair=i, source_id=key, label=label, tokens=tokens, score=score)
                )
        if len(rows) != len(reference):
            raise ValueError("Different source count")
        write(args.out / f"{name}-{args.detector}.csv", rows)
        print(name, len(rows), "passages scored")


def stress_scores(model, args):
    rows = []
    for (gen, t, p, v), key, name in conditions():
        path = archive(args.root, key, name)
        with path.open(encoding="utf-8") as f:
            inputs = ((i, r["text"], r[v]) for i, r in enumerate(map(json.loads, f)))
            for i, _, h, a in paired_scores(model, inputs, args.batch or 10):
                rows.append(
                    dict(
                        generator=gen,
                        temperature=t,
                        top_p=p,
                        variant=v,
                        pair=i,
                        human=h[1],
                        ai=a[1],
                    )
                )
        print(gen, t, p, v, flush=True)
    write(args.out / f"robustness-{args.detector}.csv", rows)


def benchmark(model, args):
    import torch

    samples = [h for _, h, _ in islice(records(args.root, "sailor"), 200)]
    rows = []
    for i, batch in enumerate(batches(samples, 10), 1):
        if model.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        values = model.score(batch)
        if model.device == "cuda":
            torch.cuda.synchronize()
        seconds = (time.perf_counter() - start) / len(batch)
        if i > 2:
            for n, s in values:
                rows.append(
                    dict(
                        sample_idx=len(rows) + 1,
                        batch_idx=i,
                        num_tokens=n,
                        latency_sec=seconds,
                        latency_ms=1000 * seconds,
                        tokens_per_sec=n / seconds,
                        bino_score=s,
                    )
                )
    write(args.out / "runtime.csv", rows)


def capybara_scores(model, args):
    rows = []
    with (DATA / "capybara.jsonl").open(encoding="utf-8") as f:
        for batch in batches(map(json.loads, f), args.batch or 10):
            scores = model.score([r["text"] for r in batch])
            for r, (n, s) in zip(batch, scores, strict=True):
                rows.append(
                    dict(passage=r["passage"], model=r["model"], tokens=n, score=s)
                )
    write(args.out / "capybara.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task", choices=("main", "robustness", "capybara", "runtime", "lengths", "all")
    )
    parser.add_argument("--detector", choices=MODELS, default="pho")
    parser.add_argument("--root", type=Path, default=Path("archives"))
    parser.add_argument("--out", type=Path, default=Path("outputs/scores"))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(DATA):
        parser.error("Use a separate output directory")
    if args.detector != "pho" and args.task in ("runtime", "lengths", "capybara"):
        parser.error("Choose pho")
    if args.task == "robustness" and args.detector == "qwen":
        parser.error("Choose pho or falcon")
    if args.batch is None and args.detector != "pho":
        args.batch = {"falcon": 4, "qwen": 1}[args.detector]
    if args.batch is not None and args.batch < 1:
        parser.error("Batch size must be positive")
    integrity()
    if args.task == "lengths":
        length_audit(args.root, args.out, tokenizer("pho"))
    else:
        if args.detector == "pho" and not args.trust_remote_code:
            parser.error(
                "Review the pinned PhoGPT code before opting in with --trust-remote-code"
            )
        model = Detector(args.detector, args.trust_remote_code)
        if args.task in ("main", "all"):
            main_scores(model, args)
        if args.task in ("robustness", "all") and args.detector != "qwen":
            stress_scores(model, args)
        if args.task in ("capybara", "all") and args.detector == "pho":
            capybara_scores(model, args)
        if args.task in ("runtime", "all") and args.detector == "pho":
            benchmark(model, args)
