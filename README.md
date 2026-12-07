# Paired Multi-Seed 6- vs 8-Block Language-Model Comparison Under a Fixed 30-Minute Training Budget — Reproduction Package

Companion data, logs, and analysis code for the manuscript **"A Paired Multi-Seed Comparison of 6- and 8-Block Language Models Under a Fixed 30-Minute Training Budget on a Consumer Laptop GPU"** (Zheyu Gu; prepared for CAICE 2027). This package corresponds to manuscript **v19.2** (v19.1 corrected a reproducibility wording and a 0.93%→0.92% denominator; v19.2 replaced the data-availability sentence with this record's DOI. The dataset, statistics, and conclusions are unchanged).

**Archived snapshot (DOI):** [10.5281/zenodo.24934866](https://doi.org/10.5281/zenodo.24934866) · **Repository:** <https://github.com/karasawa506/e1-autoresearch-multiseed-30min>

The Zenodo record archives release **v1.0.0** of this package; this repository may carry later documentation-only updates.

It reproduces every reported table value, paired test, confidence interval, sign interval, throughput figure, compute accounting input, and the two paper figures from the raw logs and CSVs. **No GPU and no training checkout are needed for analysis.**

> **Upstream-code notice.** The training code is [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch), whose tree contains no `LICENSE` file at the pinned commit. To avoid re-distributing code whose license is not explicit, this repository ships **only the experiment driver and analysis code, the collected data, and the raw logs**; it does **not** include `train.py`, `prepare.py`, or other upstream source. See [Upstream code and licensing](#6-upstream-code-and-licensing) below.

---

## 1. Quick start: reproduce the analysis

Requires Python 3.10+ with `numpy`, `pandas`, `scipy`, and `matplotlib`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements-analysis.txt

# raw logs -> data/runtime_metrics.csv + figures/*.png
python scripts/parse_logs.py

# paired statistics + compute accounting -> data/autoresearch_seeds_*.csv,
# leave_one_seed_out.csv, sign_concordance.csv, compute_accounting.csv, stdout
python scripts/analyze_seeds.py
```

The scripts use paths relative to the repository root and can be pointed elsewhere with `--logs-dir`, `--out-dir`, and `--fig-dir`.

### Key results the scripts reproduce

| Quantity (n = 4 paired seeds: 1, 2, 3, 42) | d6 | d8 |
|---|---:|---:|
| Blocks / width / heads | 6 / 384 / 3 | 8 / 512 / 4 |
| Exact parameters | 26,345,772 | 50,332,176 |
| Mean validation bpb | 1.074123 | 1.064189 |
| bpb sample SD (ddof = 1) | 0.001985 | 0.000417 |
| Mean training tokens (M) | 335.675 | 176.825 |
| Mean optimizer steps | 1280.5 | 674.5 |
| Mean training-window throughput (tok/s) | 186.4k | 98.1k |
| Mean total process time (s) | 1875.5 | 1927.8 |
| Peak VRAM (MB) | ~2001 | ~3374 |
| Model-reported MFU (%) | 2.25 | 2.33 |

Paired difference `Δ = bpb(d8) − bpb(d6)`: mean **−0.009934 bpb**, SD 0.002393, SE 0.001196, point estimate **0.0099 bpb reduction**, 95% CI **[−0.013741, −0.006126]**, paired `t(3) = −8.303`, two-sided `p = 0.00366` **under the normality assumption of the paired t-test**; exact two-sided Wilcoxon signed-rank `p = 0.1250` (with `n = 4`, the smallest attainable two-sided exact value is `2/16 = 0.125`). Cohen's `dz ≈ −4.15`. All four pairs are negative (4/4 sign concordance); the exact Clopper–Pearson 95% interval for the per-pair superiority probability is **≈ [0.40, 1.00]** (`[0.3976, 1.0000]`, written to `data/sign_concordance.csv`). Descriptive leave-one-seed-out mean differences span **[−0.01104, −0.00928] bpb**.

Throughput ratio d6/d8 ≈ **1.90×**, close to the parameter ratio **1.91×**.

### Near-equal compute accounting (notation: `N` = parameters, `D` = training tokens, as in Kaplan/Hoffmann)

Exact parameter totals and the code's FLOPs-per-token constants are machine-readable in [`data/model_geometry.json`](data/model_geometry.json) (`GPT.num_scaling_params()['total']` at the pinned commit). `python scripts/analyze_seeds.py` joins them to the four-seed mean token counts and writes [`data/compute_accounting.csv`](data/compute_accounting.csv):

- Parameter-token product `ND`: d6 `26,345,772 × 335.675e6 = 8.8436e15`; d8 `50,332,176 × 176.825e6 = 8.9000e15` (**+0.64%**). `ND` has units of parameter-tokens, **not** FLOPs.
- Standard forward/backward approximation `6ND`: **5.306e16 vs 5.340e16 FLOPs** when computed from the unrounded means. The manuscript reports "roughly 5.30/5.34e16", consistent with multiplying the already-rounded `8.84/8.90e15` by 6 (`8.84×6 = 53.04`, i.e. 5.30e16); the sub-0.2% last-digit difference is intermediate rounding and is covered by "roughly" (and `6ND` is itself an approximation; the code's embedding-excluding boundary gives a smaller absolute total).
- The code's own FLOPs-per-token estimates (`1.203258e8` d6, `2.390784e8` d8; `GPT.estimate_flops()` includes attention matmuls but excludes token/value embedding lookup and per-layer scalars from the `6N` term) combined with processed tokens give a d8/d6 integrated-FLOP ratio of **1.047 ≈ 1.05**. Its absolute boundary differs from textbook `6ND`; the ratio is the quantity quoted in the paper.
- Tokens per parameter `D/N ≈ 12.74` (d6) and `3.51` (d8), below common convergence-oriented ratios (~20). This is an early-horizon capacity–exposure observation, not a compute-optimal `N/D` allocation result.

**Why recomputing from the displayed 26.3/50.3 gives 0.75%, not 0.64%.** The logs and paper Table II print parameters rounded to one decimal million (`26.3`, `50.3`). Using those rounded values gives `8.83e15/8.89e15` and a **+0.75%** gap; the exact totals give `8.84/8.90` and **+0.64%**. The ~0.1 percentage-point difference is purely display rounding (`26.3` understates d6 by about 0.17%); both gaps are below 1% and the conclusion is unchanged. `analyze_seeds.py` also checks that `round(params_exact/1e6, 1)` matches the `params_M` CSV/log column.

---

## 2. Repository layout

```
e1_reproduction/
├── README.md
├── ENVIRONMENT.md                 # hardware, OS, Python/torch/CUDA, commit, geometry, LR probe
├── LICENSE                        # MIT for the original code (scripts/)
├── LICENSE-DATA                   # CC BY 4.0 for data, logs, figures, documentation
├── requirements-analysis.txt      # analysis-only dependencies
├── data/
│   ├── seeds_30min_new_runs.csv              # raw queue output for seeds 1,2,3 (6 runs)
│   ├── autoresearch_seeds_30min_with_seed42.csv  # all 8 runs (adds archived seed-42 pair)
│   ├── autoresearch_seeds_summary.csv       # per-depth mean/SD/range/tokens/steps
│   ├── autoresearch_seeds_paired_diffs.csv  # per-seed bpb and d8−d6
│   ├── runtime_metrics.csv                  # per-run timing/VRAM/MFU/throughput
│   ├── model_geometry.json                  # exact params + FLOPs/token + architecture/source
│   ├── compute_accounting.csv               # generated: ND, 6ND, D/N, code-FLOP ratio
│   ├── leave_one_seed_out.csv               # generated by analyze_seeds.py
│   └── sign_concordance.csv                 # generated: 4/4 Clopper–Pearson interval
├── logs/                          # the 8 paired training logs (~1 MB total)
│   ├── seed1_d6.log … seed3_d8.log
│   ├── long30_d6.log, long30_d8.log         # archived seed-42 pair (LR 0.06)
│   └── lr_perturbation/                     # exploratory seed-42 LR 0.04 probe (n=1)
│       ├── lr30_d6_m04.log
│       └── lr30_d8_m04.log
├── scripts/
│   ├── run_seeds.sh               # serial d6-then-d8 queue for seeds 1,2,3 (training driver)
│   ├── parse_logs.py              # the 8 logs -> runtime CSV + the two paper figures
│   └── analyze_seeds.py           # paired t / exact Wilcoxon / CI / dz / CP / LOO
└── figures/
    ├── fig_training_dynamics.png
    └── fig_paired_bpb.png
```

---

## 3. Data dictionary

### `autoresearch_seeds_30min_with_seed42.csv`

One row per depth × seed. Columns: `depth, seed, bpb, tokens_M, steps, params_M, start, end, rc, log`.

- Rows for seeds **1, 2, 3** were appended by `run_seeds.sh` immediately after each run; `start`/`end` are queue timestamps and `rc` is the process return code (all `0`).
- The **seed-42** pair was parsed from the earlier archived logs `long30_d6.log` / `long30_d8.log`; those runs used the same budget and hyperparameters but their queue timestamps were not recorded in this CSV, so `start`/`end` are intentionally blank.

### `runtime_metrics.csv`

Per-run fields parsed from each log's final summary block:

`depth, seed, val_bpb, training_seconds, total_seconds, peak_vram_mb, mfu_percent, total_tokens_M, num_steps, num_params_M, toksec_med, tok_per_step_M, train_throughput_tok_s, log`

- `training_seconds` — training-loop timer only; startup, shard caching, and the final validation pass are excluded (see `ENVIRONMENT.md` for the source-level boundary).
- `total_seconds` — full process time from before setup to after final validation; the real waiting cost.
- `train_throughput_tok_s = total_tokens_M × 10^6 / training_seconds`. Paper Table VI reports the **mean of the four per-run ratios**, not total tokens divided by mean seconds.
- `toksec_med` — median of the step-level instantaneous `tok/sec` readings; a different quantity retained for provenance, not the training-window throughput.

### Other CSVs

- `autoresearch_seeds_summary.csv`: `depth, n, mean, std_ddof1, minimum, maximum, tokens_M_mean, steps_mean`.
- `autoresearch_seeds_paired_diffs.csv`: `seed, 6, 8, diff_d8_minus_d6` (wide form).
- `leave_one_seed_out.csv`: `omitted_seed, n, mean_diff_d8_minus_d6` for the four three-seed subsets (descriptive only; n=3).
- `sign_concordance.csv`: `successes, n, clopper_pearson95_low, clopper_pearson95_high` for the 4/4 sign count.
- `compute_accounting.csv`: one row per depth with `params_exact`, mean `tokens_M_mean`, `ND_parameter_tokens`/`ND_e15`, `FLOPs_6ND_e16`, `D_over_N`, the code's `flops_per_token_estimated` and `integrated_code_flops`, plus d8/d6 `ND_ratio_vs_d6` and `code_flops_ratio_vs_d6`; generated by `analyze_seeds.py` from `model_geometry.json`.
- `model_geometry.json` (input, hand-recorded from the pinned training checkout): architecture fields (`vocab_size`, `sequence_length`, width/depth/heads, `window_pattern`, untied embeddings), the exact `params_exact` totals and printed FLOPs/token, with the `train.py` function definitions that produce them.

---

## 4. Statistical and interpretive conventions

- **Pairing.** Each seed contributes one d6 and one d8 run under the same protocol, so inference is on the four within-seed differences.
- **Paired t-test.** The CI and `p = 0.00366` are valid under approximate normality of the paired differences, which cannot be checked strongly at n=4.
- **Wilcoxon signed-rank.** With `n = 4` and all four signs equal, the smallest attainable two-sided exact p is `2/16 = 0.125`; this is a discrete-power floor, not evidence of equality, and does not contradict the parametric result.
- **Sign interval.** The distribution-free 4/4 count gives a wide exact Clopper–Pearson 95% interval (~[0.40, 1.00]); four pairs do not tightly bound the population superiority probability.
- **Seed 42.** The codebase's conventional default seed; its archived pair was included under the same fixed protocol, not requested after the final analysis. Because exploratory single-seed logs had been inspected earlier, this is **not** prospective pre-registration.
- **Scale, not isolated depth.** `ASPECT_RATIO=64` and head dimension 128 make width/heads co-scale with depth (d6 384/3, d8 512/4). The two points lie on one fixed-shape line, so this is a clean overall-capacity/scale contrast, but it cannot isolate the causal effect of depth; a fixed-width or fixed-parameter depth ablation answers that separate question.
- **Fixed run order.** Within every pair d6 ran first and d8 second; order was not counterbalanced. An additive warm-up/thermal shift would bias all four differences the same way and, under an additive model, would need to exceed the smallest observed magnitude (0.0066 bpb) to erase the closest pair's d8 advantage. An order effect interacting with model size is not bounded by that argument.
- **Learning-rate probe (n=1).** An exploratory same-seed (42) matrix-LR 0.04 run kept the sign: d6 1.071588 vs d8 1.065661, Δ≈−0.005927, versus that same seed's Δ=−0.006621 at LR 0.06 (~10% smaller magnitude). This is a single-run perturbation, not an estimate of mean-effect LR sensitivity; there was no per-configuration LR retuning.
- **Scope.** "d8" is the provisional pilot choice under this exact protocol, shared learning rates, corpus, hardware, budget, and seed set—not a universal depth/scale recommendation.

---

## 5. Training reproduction (optional; requires GPU and upstream code)

The analysis above is fully self-contained. To re-run the eight trainings:

1. Obtain the upstream training tree at commit `228791f` (`karpathy/autoresearch`). It does not provide a LICENSE; see below. If the author's fork is published, its URL and archived identifier will be added here and in the paper's data-availability statement.
2. Use Python 3.10 and the dependencies in `ENVIRONMENT.md` / upstream `pyproject.toml` + `uv.lock` (torch 2.9.1+cu128 was used).
3. The protocol is selected through environment overrides added on branch `autoresearch/dec1` (final commit `ab03039`):

   ```bash
   AR_DEPTH=6|8 \
   AR_SEED=1|2|3|42 \
   AR_TIME_BUDGET=1800 \
   AR_TOTAL_BATCH=262144 \
   AR_MATRIX_LR=0.06 \
   AR_EMB_LR=0.8 \
     python -u train.py
   ```

   On the 8 GB RTX 4060 Laptop, `DEVICE_BATCH_SIZE=8` was used (gradient accumulation compensates; effective batch is `2^18` tokens).
4. The corpus is [`karpathy/climbmix-400b-shuffle`](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle); the runs used shards `00000`–`00009` for training and fixed shard `06542` for validation. The loader downloads/caches shards on first use.
5. `scripts/run_seeds.sh` runs d6 then d8 for seeds 1–3 serially and appends each row to a queue CSV. It assumes the training checkout is at `$HOME/autoresearch` with its `.venv`; edit paths as needed. The seed-42 pair corresponds to `long30_d6.log` / `long30_d8.log`.
6. Optional LR probe (seed 42 default; exploratory, not part of the four-seed mean):

   ```bash
   AR_DEPTH=6|8 AR_TIME_BUDGET=1800 AR_MATRIX_LR=0.04 AR_EMB_LR=0.8 \
     python -u train.py
   ```

**Hardware dependence.** The fixed 1800 s is a *training-time* budget, not an end-to-end wall-clock guarantee: startup, shard caching, and final validation add roughly 60–130 s of total process time. A different GPU sustains a different token rate and may end at a different bpb. The exact logs are shipped so the reported numbers can be audited without reproducing the hardware.

---

## 6. Upstream code and licensing

- The training framework (`train.py`, `prepare.py`, and the rest of the upstream tree) is from [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch), whose `origin/master` tree at `228791f` contains no `LICENSE`, `COPYING`, or `NOTICE` file. This package does not re-distribute those files. The intended route to the modified training code is a public GitHub **fork** of the upstream repository (permitted by GitHub's terms), preserving upstream history and attribution; the local experiment branch is `autoresearch/dec1` at `ab03039`.
- The original experiment code (`scripts/run_seeds.sh`, `scripts/parse_logs.py`, `scripts/analyze_seeds.py`) is released under the **MIT License**; see [`LICENSE`](LICENSE).
- The collected data, raw logs, figures, tables, and documentation are released under **CC BY 4.0**; see [`LICENSE-DATA`](LICENSE-DATA). The upstream code and the ClimbMix dataset remain under their respective terms.
- The eight paired logs and the two LR-probe logs were scanned for credentials, tokens, email addresses, and local home-directory paths before packaging; only the academic contact email and hardware/run configuration remain as part of the record.

---

## 7. Data/code availability statement

The parsed per-run CSVs, raw logs (including the LR probe), analysis/plotting code, and figures are openly archived at Zenodo under DOI [10.5281/zenodo.24934866](https://doi.org/10.5281/zenodo.24934866) (release v1.0.0) and maintained at <https://github.com/karasawa506/e1-autoresearch-multiseed-30min>. Manuscript v19.2 cites the DOI in its Data and Code Availability statement.

## 8. Contact

Zheyu Gu — `2024213241@bupt.cn`

A BibTeX entry and DOI will be added after publication/proceedings assignment.
