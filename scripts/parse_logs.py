#!/usr/bin/env python3
"""Parse the eight paired training logs into ``runtime_metrics.csv`` and the
two paper figures.

The parser is read-only with respect to the raw logs. It extracts the final
summary fields printed by ``train.py`` and the per-step loss / throughput
lines.

Throughput convention (paper, Table VI)
---------------------------------------
For every run ``(d, s)`` the training-window throughput is

    v_{d,s} = N_train_{d,s} / T_train_{d,s}

where ``N_train`` is the number of training tokens reported by the run
(``total_tokens_M * 1e6``) and ``T_train`` is ``training_seconds``, i.e. the
training timer. Startup, shard caching and the final validation pass are
excluded by that timer. The full process time (startup + caching + training +
final validation) is kept separately as ``total_seconds``.

``toksec_med`` is the median of the per-step instantaneous ``tok/sec``
readings printed during training and is retained for provenance only; it is
not the token-total / training-time throughput used in the paper.

Usage
-----
    python scripts/parse_logs.py
    python scripts/parse_logs.py --logs-dir logs --out-dir data --fig-dir figures
    python scripts/parse_logs.py --no-figures
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# depth, seed, raw log file (seeds 1-3: this study's queue; 42: original pair)
RUNS = [
    (6, 1, "seed1_d6.log"),
    (8, 1, "seed1_d8.log"),
    (6, 2, "seed2_d6.log"),
    (8, 2, "seed2_d8.log"),
    (6, 3, "seed3_d6.log"),
    (8, 3, "seed3_d8.log"),
    (6, 42, "long30_d6.log"),
    (8, 42, "long30_d8.log"),
]

TAIL_FIELDS = {
    "val_bpb": float,
    "training_seconds": float,
    "total_seconds": float,
    "peak_vram_mb": float,
    "mfu_percent": float,
    "total_tokens_M": float,
    "num_steps": int,
    "num_params_M": float,
    "depth": int,
}

CSV_FIELDS = [
    "depth", "seed", "val_bpb", "training_seconds", "total_seconds",
    "peak_vram_mb", "mfu_percent", "total_tokens_M", "num_steps",
    "num_params_M", "toksec_med", "tok_per_step_M",
    "train_throughput_tok_s", "log",
]


def parse_log(path: Path) -> dict:
    text = path.read_text(errors="replace").replace("\r", "\n")
    rec: dict = {}

    # Final "key: value" summary block.
    for key, cast in TAIL_FIELDS.items():
        m = re.search(rf"^{key}\s*:\s*([-\d.eE+]+)\s*$", text, re.M)
        if m:
            try:
                rec[key] = cast(m.group(1))
            except ValueError:
                pass

    steps, losses, toks = [], [], []
    for line in text.split("\n"):
        ms = re.search(r"step\s+(\d+)\s*\(", line)
        ml = re.search(r"loss:\s*([-\d.eE+]+)", line)
        mt = re.search(r"tok/sec:\s*([\d,]+)", line)
        if ms and ml:
            steps.append(int(ms.group(1)))
            losses.append(float(ml.group(1)))
            toks.append(int(mt.group(1).replace(",", "")) if mt else np.nan)

    rec["steps_series"] = np.asarray(steps, dtype=float)
    rec["loss"] = np.asarray(losses, dtype=float)
    rec["toksec_med"] = float(np.nanmedian(toks)) if toks else np.nan

    if rec.get("total_tokens_M") and rec.get("num_steps"):
        rec["tok_per_step_M"] = rec["total_tokens_M"] / rec["num_steps"]
    else:
        # Fixed batch of 2^18 tokens/step used by the protocol.
        rec["tok_per_step_M"] = 0.262144
    return rec


def write_runtime_csv(rows: list[dict], out_path: Path) -> None:
    with out_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_FIELDS})


def print_group_means(rows: list[dict]) -> None:
    print("\n== group means (n=4) ==")
    for depth in (6, 8):
        g = [r for r in rows if int(r["depth"]) == depth]

        def avg(key: str) -> float:
            vals = [float(x[key]) for x in g if x.get(key) not in ("", None)]
            return float(np.mean(vals)) if vals else float("nan")

        print(
            "d%d train_s=%.1f total_s=%.1f vram_MB=%.0f mfu=%.2f "
            "tok/s_train-window=%.0f tok/s_step-median=%.0f tokens_M=%.1f steps=%.1f"
            % (
                depth,
                avg("training_seconds"),
                avg("total_seconds"),
                avg("peak_vram_mb"),
                avg("mfu_percent"),
                avg("train_throughput_tok_s"),
                avg("toksec_med"),
                avg("total_tokens_M"),
                avg("num_steps"),
            )
        )


def fig_training_dynamics(series: dict, out_path: Path, dpi: int) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.edgecolor": "#444", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    })
    fig, ax = plt.subplots(figsize=(7.0, 4.3), dpi=dpi)
    colors = {6: "#1f77b4", 8: "#d95f02"}
    labels = {6: "d6 (26.3M)", 8: "d8 (50.3M)"}
    for depth in (6, 8):
        first = True
        for (d, _seed), r in series.items():
            if d != depth or len(r["loss"]) == 0:
                continue
            x = (r["steps_series"] + 1) * r["tok_per_step_M"]
            ax.plot(x, r["loss"], color=colors[depth], alpha=0.35, lw=0.9,
                    label=labels[depth] if first else None)
            first = False
    ax.set_xlabel("Processed training tokens (millions)")
    ax.set_ylabel("Logged training loss (per-token CE)")
    ax.set_title("Training trajectories under the 1800-s budget (4 seeds each)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_paired(rows: list[dict], out_path: Path, dpi: int) -> None:
    by = {(int(r["depth"]), int(r["seed"])): r for r in rows}
    seed_order = [1, 2, 3, 42]
    pairs = []
    for s in seed_order:
        if (6, s) in by and (8, s) in by:
            pairs.append((
                s,
                float(by[(6, s)]["val_bpb"]),
                float(by[(8, s)]["val_bpb"]),
            ))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.6), dpi=dpi)
    for _seed, v6, v8 in pairs:
        a1.plot([0, 1], [v6, v8], "-o", color="#888", ms=4, lw=1.0,
                alpha=0.8, zorder=2)
    m6 = np.mean([p[1] for p in pairs])
    s6 = np.std([p[1] for p in pairs], ddof=1)
    m8 = np.mean([p[2] for p in pairs])
    s8 = np.std([p[2] for p in pairs], ddof=1)
    a1.errorbar([0, 1], [m6, m8], yerr=[s6, s8], fmt="_", color="black",
                ms=18, mew=2, capsize=5, zorder=3)
    a1.set_xticks([0, 1])
    a1.set_xticklabels(["d6", "d8"])
    a1.set_ylabel("Validation bpb (lower is better)")
    a1.set_title("Paired seeds (mean ± SD)")
    a1.grid(axis="x", visible=False)

    diffs = [v8 - v6 for _s, v6, v8 in pairs]
    a2.bar([str(s) for s, _v6, _v8 in pairs], diffs,
           color=["#2ca02c" if d < 0 else "#d62728" for d in diffs], width=0.6)
    a2.axhline(0, color="#333", lw=0.9)
    a2.axhline(np.mean(diffs), color="#d62728", ls="--", lw=1.3,
               label=f"mean {np.mean(diffs):+.4f}")
    for i, d in enumerate(diffs):
        a2.text(i, d - 0.00045, f"{d:+.4f}", ha="center", va="top",
                fontsize=7.5)
    a2.set_ylim(-0.014, 0.001)
    a2.set_xlabel("Seed")
    a2.set_ylabel("Δ = bpb(d8) − bpb(d6)")
    a2.set_title("All four paired differences are negative")
    a2.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs-dir", type=Path, default=root / "logs")
    ap.add_argument("--out-dir", type=Path, default=root / "data")
    ap.add_argument("--fig-dir", type=Path, default=root / "figures")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    series: dict = {}
    for depth, seed, fn in RUNS:
        path = args.logs_dir / fn
        if not path.exists():
            print("MISSING", fn)
            continue
        rec = parse_log(path)
        rec.update(depth=depth, seed=seed, log=fn)
        if rec.get("total_tokens_M") and rec.get("training_seconds"):
            rec["train_throughput_tok_s"] = (
                rec["total_tokens_M"] * 1e6 / rec["training_seconds"]
            )
        else:
            rec["train_throughput_tok_s"] = ""
        series[(depth, seed)] = rec
        rows.append(rec)
        print(
            depth, seed,
            "bpb=", rec.get("val_bpb"),
            "train_s=", rec.get("training_seconds"),
            "total_s=", rec.get("total_seconds"),
            "vram=", rec.get("peak_vram_mb"),
            "mfu=", rec.get("mfu_percent"),
            "tok/s_train=", (
                round(rec["train_throughput_tok_s"])
                if rec["train_throughput_tok_s"] != "" else "NA"
            ),
            "steps=", rec.get("num_steps"),
        )

    out_csv = args.out_dir / "runtime_metrics.csv"
    write_runtime_csv(rows, out_csv)
    print_group_means(rows)
    print("\nsaved", out_csv)

    if not args.no_figures:
        f1 = args.fig_dir / "fig_training_dynamics.png"
        f2 = args.fig_dir / "fig_paired_bpb.png"
        fig_training_dynamics(series, f1, args.dpi)
        fig_paired(rows, f2, args.dpi)
        print("saved", f1)
        print("saved", f2)


if __name__ == "__main__":
    main()
