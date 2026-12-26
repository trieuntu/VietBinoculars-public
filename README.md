# VietBinoculars

**VietBinoculars: A Zero-Shot Approach for Detecting Vietnamese LLM-Generated Text**

Trieu Hai Nguyen and Sivaswamy Akilesh

[Paper on arXiv](https://arxiv.org/abs/2509.26189) · [BibTeX](#citation)

VietBinoculars scores Vietnamese passages with a PhoGPT observer and a PhoGPT-Chat performer. This repository includes the evaluation code, archived detector scores, the Vietnamese Capybara benchmark and a downloader for the public text archives. The detector follows [Binoculars](https://arxiv.org/abs/2401.12070).

## Reproduce the results

The archived scores let you recompute the main comparisons, threshold selection, decoding and rewriting experiments, and model-pair ablation on a CPU. Figure 5 includes 21 reported summary values without individual scores. Capybara decisions from external services and measured latency are frozen observations. The [scoring instructions](#run-the-detectors-on-the-archived-texts) cover new runs of the PhoGPT, Falcon and Qwen pairs.

To use the paper release, clone the repository and enter its directory.

```sh
git clone --branch v1.0.0 https://github.com/trieuntu/VietBinoculars-public.git
cd VietBinoculars-public
```

### Offline analysis

Run from the repository root with Python 3.11. The analysis uses the standard library and verifies the SHA-256 digests in `data/SHA256SUMS` before reading the scores.

```sh
python3 -B -m vietbinoculars.replay
python3 -B -m unittest discover -s tests -v
```

Results go to `outputs/`. The test of the neural scoring formula runs when PyTorch is installed. All other tests run without packages, model access or a network connection.

| Experiment | Files in `outputs/` | Expected result |
| --- | --- | --- |
| Table 1 | `table1_lengths.csv` | 136,868 passages in five benchmarks |
| Table 2, Figures 2–3 | `calibration.csv`, `table2_in_domain.csv` | 96.32% validation accuracy at Youden’s J |
| Table 3 | `table3_out_of_domain.csv` | 7,207 TP, 161 FP, 7,061 TN, 15 FN on Gemma news at Youden’s J |
| Figures 4 and 5 | `length_bins.csv` (plotting step), `figure5_auc.csv` | Matched length bins and 33 AUROCs with sources |
| Table 4, Figure 7 | `decoding_grid.csv`, `table4_decoding.csv` | 48 settings × two detectors |
| Table 5, Figure 9 | `table5_rewriting.csv` | 369, 369 and 367 retained pairs for Sailor2-8B, Sailor2-14B and Gemma-3-12B |
| Table 7 | `table7_ablation.csv` | News AUROC of 0.999, 0.784 and 0.969 for PhoGPT, Falcon and Qwen |
| Figures 6 and 12 | `capybara_rates.csv` | 17, 15 and 9 of 21 at closest point, Youden’s J and low FPR |
| Figure 13 | `runtime_summary.csv` | 180 timed passages, mean 61.50 ms per passage |

Table 6 is provided in [rewriting_prompts.csv](data/rewriting_prompts.csv). The nine Vietnamese templates match the prompts stored in the rewriting archives. The English translations are for reference only. The archived generations are the fixed experimental inputs. This package does not regenerate stochastic continuations or query external detection services.

## Plot the results

After running the offline analysis, install NumPy and Matplotlib in Python 3.11.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.24.2 matplotlib==3.8.2
python -B -m vietbinoculars.figures
```

The plotting command writes 13 PDFs to `outputs/figures/` and exports `length_bins.csv`. The visual styling can differ from the manuscript. Figures 1 and 8 illustrate the scoring formula and the rewriting procedure.

## Retrieve and check the source texts

The downloader uses curl and verifies each file against the pinned repository revision and SHA-256 digest in [archives.json](data/archives.json). It reuses verified files. Pass `--only news` to fetch just the news splits.

```sh
python -B -m vietbinoculars.archives fetch
python -B -m vietbinoculars.archives verify
python -m pip install pyarrow==21.0.0
python -B -m vietbinoculars.archives audit
```

| Archive | Data | Persistent link |
| --- | --- | --- |
| news | Calibration, validation and test | [10.57967/hf/6233](https://doi.org/10.57967/hf/6233) |
| corpus | Vũ Trọng Phụng source corpus | [10.57967/hf/6218](https://doi.org/10.57967/hf/6218) |
| literature | Gemma and Sailor literary benchmarks | [10.57967/hf/6234](https://doi.org/10.57967/hf/6234) |
| sampling | Three generators, 16 decoding settings each | [10.57967/hf/10537](https://doi.org/10.57967/hf/10537) |
| rewriting | Original AI texts and three rewriting conditions | [10.57967/hf/10553](https://doi.org/10.57967/hf/10553) |

The audit compares full human texts byte for byte. There are 239 distinct shared texts between calibration and validation, 60 between calibration and test, and 40 between validation and test. `overlap.csv` reports the counts. `unique_finite.csv` keeps the first pair for each human text in calibration, validation, test order and excludes undefined scores. With fixed thresholds the deduplicated news test retains 7,109 pairs and yields 98.79% accuracy at Youden’s J. The main tables preserve the original splits.

## Run the detectors on the archived texts

Fetch and verify the archives first. Use a separate Python 3.11 environment on a CUDA machine for full inference. [requirements.txt](requirements.txt) pins the direct dependencies for this path. The two models must fit on the same device. The study used BF16 on an A100 with 40 GB of memory for PhoGPT. CPU execution uses FP32 and is much slower. For calibration, the default PhoGPT run follows the original batch sizes of 10, 12 or 20 pairs. Other PhoGPT scoring batches contain 10 pairs. On smaller GPUs, pass `--batch 1` to reduce peak memory. Runtime measurements always use batches of 10 individual passages.

Obtain access to [PhoGPT-4B](https://huggingface.co/vinai/PhoGPT-4B) and [PhoGPT-4B-Chat](https://huggingface.co/vinai/PhoGPT-4B-Chat) and authenticate locally with Hugging Face. Keep credentials outside this repository. Review the model code at the revisions pinned in [inference.py](vietbinoculars/inference.py) before enabling remote code for PhoGPT. The pins specify the checkpoints to use for a new run. Historical score files do not record the original commit IDs.

```sh
python -m pip install -r requirements.txt
python -B -m vietbinoculars.inference lengths
python -B -m vietbinoculars.inference all --detector pho --trust-remote-code
python -B -m vietbinoculars.inference all --detector falcon
python -B -m vietbinoculars.inference all --detector qwen
python -B -m vietbinoculars.replay --scores outputs/scores --out outputs/fresh
python -B -m vietbinoculars.figures --scores outputs/scores --out outputs/fresh
```

The three runs share `outputs/scores/`. Individual tasks are `main`, `robustness`, `capybara`, `runtime` and `lengths`. Qwen participates only in the out-of-domain ablation. Inference starts from the released texts. The comparison detectors in the Capybara evaluation and the auxiliary baselines in Figure 5 retain their archived results even when the three main model pairs are rescored. Recomputed values may vary with model revision, batch composition, hardware and precision.

### Scoring and evaluation conventions

- The numerator is the performer’s mean next-token negative log probability, masked by the shifted attention mask. The denominator averages the cross-entropy of observer and performer over all non-padding positions. The ratio uses the two mean losses directly. Lower scores favor AI. AUROC awards half credit for ties.
- The tokenizer right-truncates to 768 tokens. In the calibration archive, 18,953 passages that exceed 512 tokens have recorded lengths of 512. The [calibration schedule](data/calibration_shards.csv) applies the 512-token limit to 31,722 of 82,690 passages and 768 to the remainder. It preserves the order and pair batches of all 15 source shards. The two rows for train_18_21_part_1 preserve an intermediate partial batch. The `lengths` task checks every benchmark against the PhoGPT tokenizer. Add `--uniform` to the PhoGPT run to use 768 throughout. Use a separate output directory for that comparison.
- The main tables use the archived inclusive decision rule. The constrained ROC point is 0.7023121118545532, applied as 0.7023 in the main tables. One single-token human validation passage has no next-token score. Its historical prediction is negative. `strict_finite_only.csv` applies strict inequality and omits undefined scores. `recalibrated.csv` uses the full-precision thresholds estimated from the current calibration scores.
- Main score files contain a zero-based source ordinal, source ID, label (0 human, 1 AI), token count and score. [provenance.json](data/provenance.json) maps the 11 files to their source archives and gives the original file hashes. Two news IDs in scientific notation were restored by source order. IDs can repeat. McNemar comparisons check ordinal, source ID and label across detectors. The output includes paired discordances, continuity-corrected statistics and Wilson intervals for accuracy.
- Figure 4 follows the original length matching procedure. Each detector contributes its first observation at each shared token count and label. These are length-matched subsets with 1,046, 77 and 90 observations. They are separate from the passage pairing for McNemar. Tied lengths can give unequal decile sizes.
- The grid uses strict thresholds and AI-positive binary F1. The reference at temperature 1 and top-p 1 uses greedy decoding for Sailor2-8B and Gemma and sampling for Sailor2-14B. The 16 settings share source passages. Rewriting rows follow source order within class. Both detectors and all four variants exclude the same two empty Gemma double paraphrases at zero-based positions 75 and 197.
- The Capybara set contains [one prompt](data/prompt.txt), [21 responses](data/capybara.jsonl) and [recorded decisions](data/capybara.csv). All passages are AI-generated. The measured rate is sensitivity. External decisions are fixed observations. Unsupported tools have no inferred predictions.
- Figure 5 uses per-passage scores for both primary detectors and six additional news baselines. The entropy baseline has 7,221 observations per class. Other news baselines have 7,222 per class. Auxiliary baseline columns preserve their own class order. The other 21 cells come from [reported AUROCs](data/reported/figure5.csv). The `source` column of `figure5_auc.csv` distinguishes the two sources.
- The timing protocol processes the first 200 human literary passages in batches of 10 and discards two warmup batches. The 180 observations share 18 batch times. Each passage receives its batch duration divided by the batch size. Token throughput averages the individual token rates. Fresh timings depend on the hardware.

## Citation

If you use VietBinoculars in your research, please cite the [paper](https://arxiv.org/abs/2509.26189).

```bibtex
@misc{nguyen2026vietbinocularszeroshotapproachdetecting,
  title={VietBinoculars: A Zero-Shot Approach for Detecting Vietnamese LLM-Generated Text},
  author={Trieu Hai Nguyen and Sivaswamy Akilesh},
  year={2026},
  eprint={2509.26189},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2509.26189},
}
```

For reproducibility, also report the software release tag and dataset DOIs used in your analysis.

## License

The [MIT license](LICENSE) applies to the source code and tests. Data, model weights and third-party resources remain subject to their respective terms. This repository contains no model weights.
