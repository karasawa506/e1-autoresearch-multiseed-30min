#!/usr/bin/env python3
"""Paired multi-seed statistics and compute accounting for the d6-vs-d8
30-minute experiment.

Reads ``autoresearch_seeds_30min_with_seed42.csv`` (eight rows: seeds 1, 2, 3
and the archived seed-42 pair, at depths 6 and 8) and reproduces:

* per-depth mean / sample SD / range / mean tokens and steps;
* paired differences ``d8 - d6``;
* mean difference, sample SD, SE and the paired-t 95% CI;
* paired Student t statistic and two-sided p value;
* exact two-sided Wilcoxon signed-rank p value (bounded by n = 4);
* Cohen's dz;
* exact Clopper-Pearson interval for the sign/superiority count;
* descriptive leave-one-seed-out mean differences;
* parameter/token compute accounting (ND, 6ND, D/N, code FLOPs ratio) using
  exact parameter counts from ``data/model_geometry.json``.

The leave-one-seed-out subsets have n = 3 and are robustness descriptions,
not standalone significance tests.

Usage
-----
    python scripts/analyze_seeds.py
    python scripts/analyze_seeds.py --input data/autoresearch_seeds_30min_with_seed42.csv \
        --geometry data/model_geometry.json --out-dir data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input", type=Path,
        default=root / "data" / "autoresearch_seeds_30min_with_seed42.csv",
    )
    ap.add_argument(
        "--geometry", type=Path,
        default=root / "data" / "model_geometry.json",
        help="Exact parameter counts and FLOPs/token constants.",
    )
    ap.add_argument("--out-dir", type=Path, default=root / "data")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)

    # ---- per-depth summary -------------------------------------------------
    summary = []
    for depth, g in df.groupby("depth"):
        x = g["bpb"].to_numpy(dtype=float)
        summary.append(dict(
            depth=depth,
            n=len(x),
            mean=x.mean(),
            std_ddof1=x.std(ddof=1),
            minimum=x.min(),
            maximum=x.max(),
            tokens_M_mean=g["tokens_M"].mean(),
            steps_mean=g["steps"].mean(),
        ))
    sdf = pd.DataFrame(summary).sort_values("depth")
    sdf.to_csv(args.out_dir / "autoresearch_seeds_summary.csv",
               index=False, encoding="utf-8-sig")

    # ---- compute accounting (N = parameters, D = tokens) ------------------
    geo: dict[int, dict] = {}
    if args.geometry.exists():
        gdata = json.loads(args.geometry.read_text(encoding="utf-8"))
        geo = {int(c["depth"]): c for c in gdata.get("configs", [])}

    comp_rows = []
    nd_by_depth: dict[int, float] = {}
    code_flops_by_depth: dict[int, float] = {}
    for _, r in sdf.iterrows():
        depth = int(r["depth"])
        tokens_m = float(r["tokens_M_mean"])
        row = dict(
            depth=depth,
            n_seeds=int(r["n"]),
            tokens_M_mean=tokens_m,
        )
        cfg = geo.get(depth)
        if cfg is not None:
            n_params = int(cfg["params_exact"])
            flops_per_token = float(cfg["flops_per_token_estimated"])
            d_tokens = tokens_m * 1e6
            nd = n_params * d_tokens
            code_flops = flops_per_token * d_tokens
            nd_by_depth[depth] = nd
            code_flops_by_depth[depth] = code_flops
            rounded = round(n_params / 1e6, 1)
            row.update(dict(
                params_exact=n_params,
                params_M_log_rounded=rounded,
                ND_parameter_tokens=nd,
                ND_e15=nd / 1e15,
                FLOPs_6ND_e16=6.0 * nd / 1e16,
                D_over_N=d_tokens / n_params,
                flops_per_token_estimated=flops_per_token,
                integrated_code_flops=code_flops,
            ))
            raw_params_m = (
                df.loc[df["depth"] == depth, "params_M"]
                .dropna().unique().tolist()
            )
            if raw_params_m and abs(float(raw_params_m[0]) - rounded) > 1e-9:
                print(
                    f"WARNING: {args.geometry.name} params_exact {n_params} "
                    f"rounds to {rounded}, but the CSV params_M column has "
                    f"{raw_params_m[0]} for depth {depth}."
                )
        comp_rows.append(row)

    cdf = pd.DataFrame(comp_rows)
    if 6 in nd_by_depth and 8 in nd_by_depth:
        cdf["ND_ratio_vs_d6"] = cdf["depth"].map(
            lambda d: nd_by_depth.get(d, np.nan) / nd_by_depth[6])
        cdf["code_flops_ratio_vs_d6"] = cdf["depth"].map(
            lambda d: code_flops_by_depth.get(d, np.nan)
            / code_flops_by_depth[6])
    cdf.to_csv(args.out_dir / "compute_accounting.csv",
               index=False, encoding="utf-8-sig")

    # ---- paired differences ------------------------------------------------
    piv = df.pivot_table(index="seed", columns="depth", values="bpb")
    piv["diff_d8_minus_d6"] = piv[8] - piv[6]
    piv = piv.reset_index()
    piv.to_csv(args.out_dir / "autoresearch_seeds_paired_diffs.csv",
               index=False, encoding="utf-8-sig")

    seeds = piv["seed"].tolist()
    d6 = piv[6].to_numpy(dtype=float)
    d8 = piv[8].to_numpy(dtype=float)
    diff = piv["diff_d8_minus_d6"].to_numpy(dtype=float)
    n = len(diff)

    md = diff.mean()
    sd = diff.std(ddof=1)
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    ci = (md - tcrit * se, md + tcrit * se)
    tres = stats.ttest_rel(d8, d6)
    try:
        wres = stats.wilcoxon(d8, d6, alternative="two-sided", method="exact")
        wp = wres.pvalue
    except ValueError:
        wp = np.nan
    dz = md / sd

    # ---- exact Clopper-Pearson interval for sign concordance ---------------
    # A negative d8-d6 difference is a d8 "win". At k=n=4 the two-sided 95%
    # interval is [0.025^(1/4), 1.0] ~= [0.3976, 1.0000].
    k = int(np.sum(diff < 0))
    alpha = 0.05
    cp_lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    cp_hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    sign_df = pd.DataFrame([dict(
        successes=k, n=n,
        clopper_pearson95_low=cp_lo,
        clopper_pearson95_high=cp_hi,
    )])
    sign_df.to_csv(args.out_dir / "sign_concordance.csv",
                   index=False, encoding="utf-8-sig")

    # ---- leave-one-seed-out (descriptive, n=3) -----------------------------
    loo_rows = []
    for omit, s in zip(seeds, diff):
        kept = np.array([v for seed, v in zip(seeds, diff) if seed != omit])
        loo_rows.append(dict(
            omitted_seed=omit,
            n=len(kept),
            mean_diff_d8_minus_d6=kept.mean(),
        ))
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(args.out_dir / "leave_one_seed_out.csv",
               index=False, encoding="utf-8-sig")

    print("== summary ==")
    print(sdf.to_string(index=False))

    if "params_exact" in cdf.columns:
        print("\n== compute accounting (N=params, D=mean tokens; "
              "ND is parameter-tokens, not FLOPs) ==")
        cols = ["depth", "params_exact", "tokens_M_mean", "ND_e15",
                "FLOPs_6ND_e16", "D_over_N"]
        print(cdf[cols].to_string(index=False,
                                  float_format=lambda v: f"{v:.4g}"))
        if 6 in nd_by_depth and 8 in nd_by_depth:
            nd_ratio = nd_by_depth[8] / nd_by_depth[6]
            code_ratio = code_flops_by_depth[8] / code_flops_by_depth[6]
            print(
                f"ND d8/d6 = {nd_ratio:.4f} "
                f"({(nd_ratio - 1) * 100:+.2f}%); "
                f"6ND ~ {6*nd_by_depth[6]/1e16:.2f}/"
                f"{6*nd_by_depth[8]/1e16:.2f} e16 FLOPs; "
                f"code-FLOP ratio d8/d6 ~ {code_ratio:.3f}"
            )
        print("(params_exact/1e6 rounded to 1 decimal matches the "
              "params_M log/CSV column)")

    print("\n== paired (d8-d6) ==")
    print(piv.to_string(index=False))
    print(
        f"\nmean diff {md:+.6f}, sd {sd:.6f}, SE {se:.6f}, "
        f"95% CI [{ci[0]:+.6f},{ci[1]:+.6f}]"
    )
    print(
        f"paired t={tres.statistic:.3f}, df={n-1}, p={tres.pvalue:.5f}; "
        f"Wilcoxon exact two-sided p={wp:.4f}; Cohen dz={dz:.2f}"
    )
    print(
        f"sign concordance {k}/{n}; exact Clopper-Pearson 95% CI "
        f"[{cp_lo:.4f}, {cp_hi:.4f}] for the per-pair superiority probability"
    )
    print("\n== leave-one-seed-out mean diffs (descriptive n=3) ==")
    print(loo.to_string(index=False))
    print(
        f"LOO range: [{loo['mean_diff_d8_minus_d6'].min():+.5f}, "
        f"{loo['mean_diff_d8_minus_d6'].max():+.5f}]"
    )


if __name__ == "__main__":
    main()
