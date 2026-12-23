#!/usr/bin/env python3
"""
verify_coverage.py — Empirical coverage audit for Rogan-Gladen certification.
=============================================================================
Compares three interval constructions across a grid of true prevalence pi,
judge quality (se, sp), and calibration gold-set size (n_pos = n_neg = n_cal):

  - plug_in:      Clopper-Pearson on k/n only; ignores calibration error.
  - bootstrap:    independent stratified resampling of (k/n, se_hat, sp_hat).
  - conservative: exact simultaneous Clopper-Pearson box (alpha/3 each) with
                  global extrema evaluated at the 8 box corners.

Note: coverage is reported CONDITIONAL on not returning REFUSED (and the
refusal rate is recorded separately so nothing is hidden).

Writes:
  out/coverage_report.json
  fig_coverage.png  (and out/fig_coverage.png)
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from protocol import cp_lower, cp_upper


def _cp_tables(n: int, alpha: float):
    ks = np.arange(n + 1)
    lo = np.array([cp_lower(int(k), n, alpha) for k in ks])
    hi = np.array([cp_upper(int(k), n, alpha) for k in ks])
    return lo, hi


def _box_extrema_vec(p_lo, p_hi, se_lo, se_hi, sp_lo, sp_hi):
    corners = []
    for p in (p_lo, p_hi):
        for se in (se_lo, se_hi):
            for sp in (sp_lo, sp_hi):
                corners.append(np.clip((p + sp - 1.0) / (se + sp - 1.0), 0.0, 1.0))
    stack = np.stack(corners, axis=0)
    return stack.min(axis=0), stack.max(axis=0)


def simulate_cell(
    pi_true: float,
    se_true: float,
    sp_true: float,
    n_eval: int,
    n_cal: int,
    *,
    alpha: float = 0.05,
    j_min: float = 0.10,
    trials: int = 2000,
    n_boot: int = 800,
    rng: np.random.Generator,
):
    p_true = pi_true * se_true + (1.0 - pi_true) * (1.0 - sp_true)
    k = rng.binomial(n_eval, p_true, size=trials)
    se_k = rng.binomial(n_cal, se_true, size=trials)
    sp_k = rng.binomial(n_cal, sp_true, size=trials)

    # Precompute exact CP lookup tables
    p_lo_a, p_hi_a = _cp_tables(n_eval, alpha)
    se_lo_a, _ = _cp_tables(n_cal, alpha)
    sp_lo_a, _ = _cp_tables(n_cal, alpha)

    p_lo_3, p_hi_3 = _cp_tables(n_eval, alpha / 3.0)
    se_lo_3, se_hi_3 = _cp_tables(n_cal, alpha / 3.0)
    sp_lo_3, sp_hi_3 = _cp_tables(n_cal, alpha / 3.0)

    # 1) plug_in
    se_h = se_k / n_cal
    sp_h = sp_k / n_cal
    j_lo_std = se_lo_a[se_k] + sp_lo_a[sp_k] - 1.0
    keep_std = j_lo_std >= j_min
    denom_pt = np.maximum(se_h + sp_h - 1.0, 1e-12)
    pi_lo_pi = np.clip((p_lo_a[k] + sp_h - 1.0) / denom_pt, 0.0, 1.0)
    pi_hi_pi = np.clip((p_hi_a[k] + sp_h - 1.0) / denom_pt, 0.0, 1.0)
    cov_pi = float(((pi_lo_pi[keep_std] <= pi_true) & (pi_true <= pi_hi_pi[keep_std])).mean()) if keep_std.any() else float("nan")
    wid_pi = float((pi_hi_pi[keep_std] - pi_lo_pi[keep_std]).mean()) if keep_std.any() else float("nan")

    # 2) conservative (alpha/3 simultaneous box, 8-corner exact extrema)
    j_lo_3 = se_lo_3[se_k] + sp_lo_3[sp_k] - 1.0
    keep_3 = j_lo_3 >= j_min
    if keep_3.any():
        lo_c, hi_c = _box_extrema_vec(
            p_lo_3[k[keep_3]], p_hi_3[k[keep_3]],
            se_lo_3[se_k[keep_3]], se_hi_3[se_k[keep_3]],
            sp_lo_3[sp_k[keep_3]], sp_hi_3[sp_k[keep_3]],
        )
        cov_c = float(((lo_c <= pi_true) & (pi_true <= hi_c)).mean())
        wid_c = float((hi_c - lo_c).mean())
    else:
        cov_c = wid_c = float("nan")

    # 3) stratified bootstrap (subsample 600 trials for speed when needed)
    idx_b = np.where(keep_std)[0][:600]
    if len(idx_b):
        p_hat = k[idx_b] / n_eval
        pb = rng.binomial(n_eval, p_hat[:, None], size=(len(idx_b), n_boot)) / n_eval
        seb = rng.binomial(n_cal, se_h[idx_b][:, None], size=(len(idx_b), n_boot)) / n_cal
        spb = rng.binomial(n_cal, sp_h[idx_b][:, None], size=(len(idx_b), n_boot)) / n_cal
        den = seb + spb - 1.0
        pib = np.where(den > 0.0, np.clip((pb + spb - 1.0) / np.where(den > 0.0, den, 1.0), 0.0, 1.0), np.nan)
        lo_b = np.nanquantile(pib, alpha / 2.0, axis=1)
        hi_b = np.nanquantile(pib, 1.0 - alpha / 2.0, axis=1)
        cov_b = float(((lo_b <= pi_true) & (pi_true <= hi_b)).mean())
        wid_b = float((hi_b - lo_b).mean())
    else:
        cov_b = wid_b = float("nan")

    return dict(
        pi_true=pi_true, se_true=se_true, sp_true=sp_true,
        n_eval=n_eval, n_cal=n_cal, trials=trials,
        refusal_rate_std=round(float((~keep_std).mean()), 4),
        refusal_rate_cons=round(float((~keep_3).mean()), 4),
        plug_in=dict(coverage=round(cov_pi, 4), mean_width=round(wid_pi, 4)),
        bootstrap=dict(coverage=round(cov_b, 4), mean_width=round(wid_b, 4)),
        conservative=dict(coverage=round(cov_c, 4), mean_width=round(wid_c, 4)),
    )


def make_figure(rows, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    judges = [(0.90, 0.97, "Good judge (se=0.90, sp=0.97)"),
              (0.55, 0.98, "Weak judge (se=0.55, sp=0.98)")]
    n_cals = sorted({r["n_cal"] for r in rows})
    methods = [("plug_in", "plug-in (no cal. error)", "#b00020", "s", "-"),
               ("bootstrap", "stratified bootstrap", "#e08214", "^", "--"),
               ("conservative", "conservative CP box (α/3)", "#1f6feb", "o", "-")]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), sharey=True)
    for ax, (se_t, sp_t, title) in zip(axes, judges):
        for mkey, mlabel, col, mk, ls in methods:
            # Show worst-case (min) and median coverage across pi values
            xs = np.arange(len(n_cals))
            mins, meds = [], []
            for nc in n_cals:
                vals = [r[mkey]["coverage"] for r in rows
                        if r["se_true"] == se_t and r["sp_true"] == sp_t and r["n_cal"] == nc]
                mins.append(min(vals))
                meds.append(float(np.median(vals)))
            ax.plot(xs, meds, color=col, marker=mk, ls=ls, lw=2.0, ms=6.5, label=mlabel)
            ax.fill_between(xs, mins, meds, color=col, alpha=0.10)
        ax.axhline(0.95, ls=":", color="#222222", lw=1.3, label="95% target" if se_t == 0.90 else None)
        ax.set_xticks(np.arange(len(n_cals)))
        ax.set_xticklabels([f"n_cal={nc}\nper class" for nc in n_cals], fontsize=8.5)
        ax.set_ylim(0.50, 1.02)
        ax.set_title(title, loc="left", fontsize=9.8, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("empirical coverage (median; shaded to worst π)")
    axes[0].legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="white", edgecolor="none")
    fig.suptitle("Why calibration uncertainty matters: empirical 95% coverage (n_eval=200, 2,000 trials/cell)",
                 fontsize=10.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    os.makedirs("out", exist_ok=True)
    rng = np.random.default_rng(20261223)
    n_eval = 200
    pis = [0.05, 0.15, 0.40, 0.64, 0.85]
    n_cals = [40, 100, 250]
    judges = [(0.90, 0.97), (0.55, 0.98)]

    rows = []
    print(f"{'judge':<12} {'n_cal':>5} {'pi':>5} | {'plug_in':>8} {'boot':>8} {'cons':>8} | {'w_cons':>6} {'ref_c':>6}")
    print("-" * 74)
    for se_t, sp_t in judges:
        for nc in n_cals:
            for pi_t in pis:
                r = simulate_cell(pi_t, se_t, sp_t, n_eval, nc, trials=2000, rng=rng)
                rows.append(r)
                print(f"({se_t:.2f},{sp_t:.2f}) {nc:>5} {pi_t:>5.2f} | "
                      f"{r['plug_in']['coverage']:>8.3f} {r['bootstrap']['coverage']:>8.3f} "
                      f"{r['conservative']['coverage']:>8.3f} | "
                      f"{r['conservative']['mean_width']:>6.3f} {r['refusal_rate_cons']:>6.3f}")

    # Coin-flip sanity check
    cf = simulate_cell(0.64, 0.50, 0.50, n_eval, 250, trials=1000, rng=rng)
    report = dict(
        settings=dict(n_eval=n_eval, alpha=0.05, j_min=0.10, trials=2000),
        cells=rows,
        coinflip_check=cf,
        summary=dict(
            min_coverage_plug_in=min(r["plug_in"]["coverage"] for r in rows),
            min_coverage_bootstrap=min(r["bootstrap"]["coverage"] for r in rows),
            min_coverage_conservative=min(r["conservative"]["coverage"] for r in rows),
            coinflip_refusal_rate_cons=cf["refusal_rate_cons"],
        ),
    )
    with open("out/coverage_report.json", "w") as f:
        json.dump(report, f, indent=2)
    make_figure(rows, "out/fig_coverage.png")
    shutil.copyfile("out/fig_coverage.png", "fig_coverage.png")
    print("\nSummary:", json.dumps(report["summary"], indent=2))
    print("Wrote out/coverage_report.json and fig_coverage.png")


if __name__ == "__main__":
    main()
