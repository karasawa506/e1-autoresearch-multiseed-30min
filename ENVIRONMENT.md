# Compute and software environment

This file records the environment used for the eight reported runs. It is a
factual record, not a claim that identical throughput is reproducible on
other hardware: the 1800 s wall budget fixes training time, while the number
of processed tokens and therefore the final bpb depend on GPU speed, memory,
and kernel availability.

## Hardware

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB VRAM
- NVIDIA driver: 560.94
- Host: Windows with WSL2 (kernel `6.6.87.2-microsoft-standard-WSL2`)
- Guest OS: Ubuntu 24.04.2 LTS

## Training software

- Python 3.10.22 (the upstream `.python-version` pins `3.10`)
- PyTorch `2.9.1+cu128` (bundled CUDA 12.8); `torch.cuda.is_available() == True`
- Training dependencies (from the upstream `pyproject.toml`):
  `kernels>=0.11.7`, `matplotlib>=3.10.8`, `numpy>=2.2.6`,
  `pandas>=2.3.3`, `pyarrow>=21.0.0`, `requests>=2.32.0`,
  `rustbpe>=0.1.0`, `tiktoken>=0.11.0`, `torch==2.9.1` from the
  `https://download.pytorch.org/whl/cu128` index.
- The complete resolved dependency graph is the upstream project's
  `uv.lock` (not re-shipped here; obtain it with the source tree).

## Code version

- Upstream repository: <https://github.com/karpathy/autoresearch>
- Upstream baseline: `origin/master` at commit
  `228791f` ("Merge pull request #342 from kaizen-38/feat/bug-fix").
- Local experiment branch: `autoresearch/dec1`.
- Final commit used by the paired seed runs:
  `ab030398b30c2a6fcb56e63ebea689a4c91d8965`
  ("add AR_SEED override and paired multi-seed 30min queue").
- At that commit the tracked `train.py` and `run_seeds.sh` were clean; the raw
  logs and CSVs were untracked artifacts and are shipped in this data package.

The local changes over upstream are small environment-variable overrides
(`AR_TIME_BUDGET`, `AR_DEPTH`, `AR_SEED`, `AR_TOTAL_BATCH`, `AR_MATRIX_LR`,
`AR_EMB_LR`) plus the queue scripts, and the protocol hyperparameters used
here (`TOTAL_BATCH_SIZE=2**18`, `MATRIX_LR=0.06`, `EMBEDDING_LR=0.8`,
`DEVICE_BATCH_SIZE=8` for 8 GB). See the README "Training reproduction"
section and `scripts/run_seeds.sh`.

## Model geometry (depth-indexed specification family)

`ASPECT_RATIO=64` and the head dimension is 128; model width is
`64 * depth`, rounded up to a multiple of 128, and the head count is
`width / 128`. Therefore d6 = 6 blocks / width 384 / 3 heads and
d8 = 8 blocks / width 512 / 4 heads. Exact parameter counts are
**26,345,772** (d6) and **50,332,176** (d8), equal to
`GPT.num_scaling_params()['total']` = `wte + value_embeds + lm_head +
transformer_matrices + scalars`; the log line `num_params_M` prints these
rounded to one decimal million (`26.3`/`50.3`). The logs report estimated
FLOPs per token of `1.203258e8` and `2.390784e8` from `GPT.estimate_flops()`
(`6*(nparams - wte - value_embeds - scalars) + attention`). Both constants
are stored machine-readably in `data/model_geometry.json`;
`analyze_seeds.py` joins them to mean tokens and writes
`data/compute_accounting.csv` (`ND`, `6ND`, `D/N`, code-FLOP ratio). Width,
head count, depth, and capacity co-scale on one fixed-shape line, so this is
an overall-scale contrast rather than an isolated-depth ablation.

## Run order

Within every seed the queue (`scripts/run_seeds.sh`) ran d6 first and d8
second (d6, d8, d6, d8, ...), i.e. run-to-run alternation but a fixed order
inside each pair. Order was not counterbalanced (no ABBA/randomization).

## Exploratory learning-rate probe (seed 42, n = 1)

After the four-seed runs, one exploratory same-seed perturbation used
`AR_MATRIX_LR=0.04`, `AR_EMB_LR=0.8`, `AR_TIME_BUDGET=1800`, with `AR_SEED`
unset (code default 42). Raw logs are in
`logs/lr_perturbation/lr30_d6_m04.log` (d6 val bpb 1.071588, 336.6M tokens,
1284 steps) and `logs/lr_perturbation/lr30_d8_m04.log` (d8 val bpb 1.065661,
177.7M tokens). The same-seed LR 0.06 reference is the seed-42 pair in
`logs/long30_d6.log` / `logs/long30_d8.log` (1.071384 / 1.064763). This is
single-run sensitivity evidence, **not** part of the four-seed mean, and it
does not quantify mean-effect LR sensitivity.

## Data and tokenizer

- Corpus: Hugging Face dataset
  [`karpathy/climbmix-400b-shuffle`](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle).
- Training shards: `shard_00000` through `shard_00009`.
- Fixed validation shard: `shard_06542`.
- BPE vocabulary size 8192; sequence length 2048.

## Timing fields printed by `train.py`

From the source at the commit above:

- `training_seconds` is `total_training_time`, accumulated inside the
  training loop. Startup, tokenizer/data setup and shard caching occur before
  `t_start_training`; the final `evaluate_bpb(...)` validation occurs after
  the loop. Neither is included in `training_seconds`.
- `total_seconds` is `t_end - t_start`, measured from before setup to after
  the final validation pass, and therefore includes startup/caching and the
  final validation.

## Analysis software

The parsing and statistics scripts in `scripts/` use Python 3.10+ with
`numpy`, `pandas`, `scipy`, and `matplotlib`; see
`requirements-analysis.txt`. No GPU is required to re-run them against the
shipped logs and CSVs. `analyze_seeds.py` additionally writes
`data/sign_concordance.csv` with the exact Clopper–Pearson interval and
`data/compute_accounting.csv` with the exact-parameter compute accounting.
