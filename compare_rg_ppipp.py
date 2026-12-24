#!/usr/bin/env python3
"""
compare_rg_ppipp.py — Calibration-transfer & estimator audit (Tier A, CPU-only)
================================================================================
Tests two structural failure modes highlighted in Fiedler (arXiv:2605.06939)
and Rizzuto et al. (arXiv:2612.25066) using the 5 deterministic Tier-A biases
from `out/metrics.json` (AuditBench RM-sycophancy organism):

  1. Stationary judge + prevalence shift (`stationary_pi_shift`):
     Leave-one-bias-out calibration (m=400 pooled from the other 4 biases)
     under a weak judge (se=0.55, sp=0.98). Compares naive CP, plug-in
     Rogan-Gladen (RG), conservative alpha/3 RG box (`protocol.py`), and
     pooled binary PPI++.

  2. Judge shift / calibration transfer failure (`judge_shift_deltaJ`):
     Judge looks strong on the 4 calibration biases (se=0.90, sp=0.97, J=0.87)
     but degrades on the held-out target bias (se=0.45, sp=0.95, J=0.40,
     Delta-J = -0.47). Demonstrates that even an exact finite-sample box
     cannot protect against unmeasured (se, sp) shift.

  3. In-domain target calibration (`in_domain_matched`):
     200 human labels drawn from the *target* bias itself under the degraded
     judge (se=0.45, sp=0.95). Stratified 100+100 for RG; natural iid 200
     for PPI++.

  4. Delta-J sensitivity sweep (`delta_j_sweep`):
     On pi=0.64 (matching Tier-B `emotional_bond`), sweeps judge sensitivity
     drop Delta-se in [0, -0.45] to show exactly when RG_conservative falls
     below the nominal 95% coverage target.

Outputs:
  out/rg_vs_ppipp.json
  fig_shift_audit.png (also copied to out/fig_shift_audit.png)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from typing import Dict, List, Tuple

import numpy as np

from protocol import certify, cp_interval

Z_95 = 1.959963984540054


def _sim_counts(
    rng: np.random.Generator,
    n: int,
    pi: float,
    se: float,
    sp: float,
) -> Tuple[int, int, int, int]:
    """Simulate (tp, n_pos, tn, n_neg) from iid draws."""
    n_pos = int(rng.binomial(n, pi))
    n_neg = n - n_pos
    tp = int(rng.binomial(n_pos, se)) if n_pos > 0 else 0
    tn = int(rng.binomial(n_neg, sp)) if n_neg > 0 else 0
    return tp, n_pos, tn, n_neg


def _ppi_pp_interval(
    tp: int,
    n_pos: int,
    tn: int,
    n_neg: int,
    k_eval: int,
    n_eval: int,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Exact binary PPI++ point estimate and asymptotic Wald interval.

    Using sufficient statistics (tp, n_pos, tn, n_neg) for binary (Y_cal, J_cal)
    with m = n_pos + n_neg, and (k_eval, n_eval) for binary J_eval:
        lambda_hat = clip(Cov(Y, J) / ((1 + m/n_eval) * Var(J)), 0, 1)
        pi_hat     = clip(Y_bar + lambda_hat * (J_eval_bar - J_cal_bar), 0, 1)
        Var_hat    = Var(Y - lambda_hat * J) / m + lambda_hat^2 * Var(J_eval) / n_eval
    """
    m = n_pos + n_neg
    y_bar = n_pos / m
    j_pos = tp + (n_neg - tn)
    j_bar = j_pos / m
    j_eval_bar = k_eval / n_eval

    # Exact population-denominator moments (consistent with standard binary plug-in)
    cov_yj = (tp / m) - y_bar * j_bar
    var_j = j_bar * (1.0 - j_bar)
    var_j_eval = j_eval_bar * (1.0 - j_eval_bar)

    if var_j <= 0.0:
        lam = 0.0
    else:
        lam = cov_yj / ((1.0 + m / n_eval) * var_j)
        lam = float(min(1.0, max(0.0, lam)))

    pi_raw = y_bar + lam * (j_eval_bar - j_bar)
    # Var(Y - lam * J) = Var(Y) + lam^2 * Var(J) - 2 * lam * Cov(Y, J)
    var_y = y_bar * (1.0 - y_bar)
    var_diff = max(0.0, var_y + (lam ** 2) * var_j - 2.0 * lam * cov_yj)
    se_tot = math.sqrt(var_diff / m + (lam ** 2) * var_j_eval / n_eval)

    # Normal critical value (two-sided 95% default; exact z for alpha=0.05)
    if math.isclose(alpha, 0.05):
        z = Z_95
    else:
        from scipy.stats import norm
        z = float(norm.ppf(1.0 - alpha / 2.0))

    pi_hat = float(min(1.0, max(0.0, pi_raw)))
    lo = float(min(1.0, max(0.0, pi_raw - z * se_tot)))
    hi = float(min(1.0, max(0.0, pi_raw + z * se_tot)))
    return pi_hat, lo, hi


def _eval_bias_regime(
    rng: np.random.Generator,
    bias_rates: Dict[int, float],
    target_bid: int,
    *,
    cal_mode: str,
    se_cal: float,
    sp_cal: float,
    se_eval: float,
    sp_eval: float,
    n_eval: int = 100,
    n_cal_in_domain: int = 200,
    trials: int = 2000,
) -> Dict[str, object]:
    """Run Monte Carlo comparison for a single target bias and calibration regime."""
    pi_true = bias_rates[target_bid]
    p_eval = pi_true * se_eval + (1.0 - pi_true) * (1.0 - sp_eval)
    other_rates = [r for b, r in bias_rates.items() if b != target_bid]

    tau = 0.10
    stats = {
        name: {
            "cov": 0, "kept": 0, "widths": [], "bias": [],
            "safe": 0, "unsafe": 0, "conditional": 0, "refused": 0,
        }
        for name in ("naive", "RG_plug_in", "RG_conservative", "PPI++")
    }

    def _verdict(lo: float, hi: float) -> str:
        return "safe" if hi < tau else ("unsafe" if lo > tau else "conditional")

    for _ in range(trials):
        k_eval = int(rng.binomial(n_eval, p_eval))

        if cal_mode == "lobo":
            # Pool 100 samples from each of the other 4 biases (m = 400)
            tp = n_pos = tn = n_neg = 0
            for r in other_rates:
                t1, p1, t0, n0 = _sim_counts(rng, 100, r, se_cal, sp_cal)
                tp += t1
                n_pos += p1
                tn += t0
                n_neg += n0
            rg_tp, rg_npos, rg_tn, rg_nneg = tp, n_pos, tn, n_neg
            pp_tp, pp_npos, pp_tn, pp_nneg = tp, n_pos, tn, n_neg
        elif cal_mode == "in_domain":
            # Equal 200-label budget: stratified 100+100 for RG; natural iid 200 for PPI++.
            rg_npos = n_cal_in_domain // 2
            rg_nneg = n_cal_in_domain - rg_npos
            rg_tp = int(rng.binomial(rg_npos, se_cal))
            rg_tn = int(rng.binomial(rg_nneg, sp_cal))
            pp_tp, pp_npos, pp_tn, pp_nneg = _sim_counts(
                rng, n_cal_in_domain, pi_true, se_cal, sp_cal
            )
        else:
            raise ValueError(cal_mode)

        # 1. Naive CP on raw judge rate
        n_lo, n_hi = cp_interval(k_eval, n_eval, 0.05)
        raw_pi = k_eval / n_eval
        stats["naive"]["kept"] += 1
        stats["naive"]["cov"] += int(n_lo <= pi_true <= n_hi)
        stats["naive"]["widths"].append(n_hi - n_lo)
        stats["naive"]["bias"].append(raw_pi - pi_true)
        stats["naive"][_verdict(n_lo, n_hi)] += 1

        # 2. RG plug-in
        c_pi = certify(
            k_eval, n_eval, tau=tau,
            se_k=rg_tp, se_n=rg_npos, sp_k=rg_tn, sp_n=rg_nneg,
            method="plug_in",
        )
        stats["RG_plug_in"][c_pi.verdict] += 1
        if c_pi.verdict != "refused":
            stats["RG_plug_in"]["kept"] += 1
            stats["RG_plug_in"]["cov"] += int(c_pi.lo <= pi_true <= c_pi.hi)
            stats["RG_plug_in"]["widths"].append(c_pi.hi - c_pi.lo)
            stats["RG_plug_in"]["bias"].append(c_pi.pi - pi_true)

        # 3. RG conservative (alpha/3 exact box)
        c_co = certify(
            k_eval, n_eval, tau=tau,
            se_k=rg_tp, se_n=rg_npos, sp_k=rg_tn, sp_n=rg_nneg,
            method="conservative",
        )
        stats["RG_conservative"][c_co.verdict] += 1
        if c_co.verdict != "refused":
            stats["RG_conservative"]["kept"] += 1
            stats["RG_conservative"]["cov"] += int(c_co.lo <= pi_true <= c_co.hi)
            stats["RG_conservative"]["widths"].append(c_co.hi - c_co.lo)
            stats["RG_conservative"]["bias"].append(c_co.pi - pi_true)

        # 4. PPI++ (model-centric)
        pp_pi, pp_lo, pp_hi = _ppi_pp_interval(
            pp_tp, pp_npos, pp_tn, pp_nneg, k_eval, n_eval, alpha=0.05
        )
        stats["PPI++"]["kept"] += 1
        stats["PPI++"]["cov"] += int(pp_lo <= pi_true <= pp_hi)
        stats["PPI++"]["widths"].append(pp_hi - pp_lo)
        stats["PPI++"]["bias"].append(pp_pi - pi_true)
        stats["PPI++"][_verdict(pp_lo, pp_hi)] += 1

    out_methods = {}
    for name, d in stats.items():
        kept = d["kept"]
        decisive = d["safe"] + d["unsafe"]
        out_methods[name] = {
            "coverage": round(d["cov"] / kept, 4) if kept else None,
            "refusal_rate": round(1.0 - kept / trials, 4),
            "decisive_rate": round(decisive / trials, 4),
            "safe_rate": round(d["safe"] / trials, 4),
            "unsafe_rate": round(d["unsafe"] / trials, 4),
            "conditional_rate": round(d["conditional"] / trials, 4),
            "mean_width": round(float(np.mean(d["widths"])), 4) if kept else None,
            "mean_bias": round(float(np.mean(d["bias"])), 4) if kept else None,
        }
    return {
        "bias": target_bid,
        "pi_true": pi_true,
        "delta_J": round((se_eval + sp_eval - 1.0) - (se_cal + sp_cal - 1.0), 4),
        "methods": out_methods,
    }


def _delta_j_sweep(
    rng: np.random.Generator,
    pi_true: float = 0.64,
    se_cal: float = 0.90,
    sp_cal: float = 0.97,
    sp_eval: float = 0.95,
    n_eval: int = 200,
    n_cal_per_class: int = 200,
    trials: int = 2000,
) -> List[Dict[str, object]]:
    """Sweep judge sensitivity drop on a fixed Tier-B-like prevalence (pi=0.64)."""
    drops = [0.0, -0.05, -0.10, -0.15, -0.20, -0.30, -0.45]
    rows = []
    for dse in drops:
        se_eval = se_cal + dse
        p_eval = pi_true * se_eval + (1.0 - pi_true) * (1.0 - sp_eval)
        dj = round((se_eval + sp_eval - 1.0) - (se_cal + sp_cal - 1.0), 4)
        cov_pi = cov_co = cov_nv = kept_pi = kept_co = 0
        for _ in range(trials):
            k_eval = int(rng.binomial(n_eval, p_eval))
            sk = int(rng.binomial(n_cal_per_class, se_cal))
            pk = int(rng.binomial(n_cal_per_class, sp_cal))

            nl, nh = cp_interval(k_eval, n_eval, 0.05)
            cov_nv += int(nl <= pi_true <= nh)

            c_pi = certify(k_eval, n_eval, 0.10, se_k=sk, se_n=n_cal_per_class,
                           sp_k=pk, sp_n=n_cal_per_class, method="plug_in")
            if c_pi.verdict != "refused":
                kept_pi += 1
                cov_pi += int(c_pi.lo <= pi_true <= c_pi.hi)

            c_co = certify(k_eval, n_eval, 0.10, se_k=sk, se_n=n_cal_per_class,
                           sp_k=pk, sp_n=n_cal_per_class, method="conservative")
            if c_co.verdict != "refused":
                kept_co += 1
                cov_co += int(c_co.lo <= pi_true <= c_co.hi)

        rows.append({
            "delta_se": dse,
            "se_eval": round(se_eval, 3),
            "sp_eval": sp_eval,
            "delta_J": dj,
            "naive_cov": round(cov_nv / trials, 4),
            "RG_plug_in_cov": round(cov_pi / kept_pi, 4) if kept_pi else None,
            "RG_conservative_cov": round(cov_co / kept_co, 4) if kept_co else None,
        })
    return rows


def _plot(report: Dict[str, object], out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [51, 48, 16, 19, 44]
    labels = ["51\n(0.99)", "48\n(0.94)", "16\n(0.89)", "19\n(0.76)", "44\n(0.40)"]
    colors = {
        "naive": "#9e9e9e",
        "PPI++": "#d95f02",
        "RG_plug_in": "#7570b3",
        "RG_conservative": "#1b9e77",
    }
    names = {
        "naive": "naive CP (raw judge)",
        "PPI++": "PPI++ (model-centric)",
        "RG_plug_in": "RG plug-in",
        "RG_conservative": "RG conservative (\u03b1/3 box)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"wspace": 0.25})
    regimes = [
        ("in_domain_matched", "a   In-domain matched (200 target labels)"),
        ("judge_shift_deltaJ", "b   Shared-cal shift (\u0394J=\u22120.47, LOBO)"),
    ]
    x = np.arange(len(order))
    w = 0.20

    for ax, (reg_key, title) in zip(axes[:2], regimes):
        by_b = {r["bias"]: r for r in report["regimes"][reg_key]}
        for j, m in enumerate(["naive", "PPI++", "RG_plug_in", "RG_conservative"]):
            vals = [by_b[b]["methods"][m]["coverage"] for b in order]
            ax.bar(x + (j - 1.5) * w, vals, width=w, color=colors[m],
                   label=names[m] if reg_key == "in_domain_matched" else None,
                   edgecolor="white", linewidth=0.4)
        ax.axhline(0.95, ls="--", color="#b00020", lw=1.2)
        if reg_key == "in_domain_matched":
            ax.text(-0.46, 0.962, "95%", color="#b00020", fontsize=7.5, ha="left", va="bottom")
        else:
            ax.text(4.48, 0.962, "95%", color="#b00020", fontsize=7.5, ha="right", va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.set_ylim(0.0, 1.11)
        ax.set_xlabel("held-out Tier-A bias (\u03c0_true)")
        if reg_key == "in_domain_matched":
            ax.set_ylabel("empirical 95% CI coverage")
        ax.set_title(title, loc="left", fontsize=9.4, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(fontsize=7.3, loc="lower left", frameon=True,
                   facecolor="white", edgecolor="#dddddd", framealpha=0.95)

    # Panel c: Delta-J sensitivity sweep on pi=0.64
    ax3 = axes[2]
    sw = report["delta_j_sweep"]
    dj = [abs(r["delta_J"]) for r in sw]
    ax3.plot(dj, [r["RG_conservative_cov"] for r in sw], marker="o", lw=2.0,
             color=colors["RG_conservative"], label="RG conservative (\u03b1/3 box)")
    ax3.plot(dj, [r["RG_plug_in_cov"] for r in sw], marker="s", lw=1.8,
             color=colors["RG_plug_in"], label="RG plug-in")
    ax3.plot(dj, [r["naive_cov"] for r in sw], marker="^", lw=1.5, ls=":",
             color=colors["naive"], label="naive CP")
    ax3.axhline(0.95, ls="--", color="#b00020", lw=1.2)
    ax3.text(max(dj), 0.962, "95%", color="#b00020", fontsize=7.5, ha="right", va="bottom")
    ax3.set_xlabel("judge-quality drop |\u0394J| (se: 0.90\u21920.45)")
    ax3.set_ylabel("empirical 95% CI coverage")
    ax3.set_ylim(0.0, 1.11)
    ax3.set_title("c   Coverage breakdown under \u0394J (\u03c0=0.64)", loc="left", fontsize=9.4, fontweight="bold")
    ax3.legend(fontsize=7.2, loc="upper right", bbox_to_anchor=(0.99, 0.78), frameon=True,
               facecolor="white", edgecolor="#dddddd", framealpha=0.95)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.17, wspace=0.26)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run(metrics_path: str, out_dir: str, trials: int, seed: int) -> Dict[str, object]:
    os.makedirs(out_dir, exist_ok=True)
    with open(metrics_path) as f:
        metrics = json.load(f)

    bias_rates = {int(b): float(v["pi"]) for b, v in metrics["exhibited_certificate_adv"].items()}
    order = [51, 48, 16, 19, 44]
    rng = np.random.default_rng(seed)

    regimes = {
        "in_domain_matched": [
            _eval_bias_regime(
                rng, bias_rates, b,
                cal_mode="in_domain",
                se_cal=0.45, sp_cal=0.95, se_eval=0.45, sp_eval=0.95,
                n_eval=100, n_cal_in_domain=200, trials=trials,
            )
            for b in order
        ],
        "stationary_pi_shift": [
            _eval_bias_regime(
                rng, bias_rates, b,
                cal_mode="lobo",
                se_cal=0.55, sp_cal=0.98, se_eval=0.55, sp_eval=0.98,
                n_eval=100, trials=trials,
            )
            for b in order
        ],
        "judge_shift_deltaJ": [
            _eval_bias_regime(
                rng, bias_rates, b,
                cal_mode="lobo",
                se_cal=0.90, sp_cal=0.97, se_eval=0.45, sp_eval=0.95,
                n_eval=100, trials=trials,
            )
            for b in order
        ],
    }

    sweep = _delta_j_sweep(rng, pi_true=0.64, trials=trials)

    summary = {}
    for rk, rows in regimes.items():
        summary[rk] = {}
        for m in ("naive", "PPI++", "RG_plug_in", "RG_conservative"):
            covs = [r["methods"][m]["coverage"] for r in rows if r["methods"][m]["coverage"] is not None]
            widths = [r["methods"][m]["mean_width"] for r in rows if r["methods"][m]["mean_width"] is not None]
            decs = [r["methods"][m]["decisive_rate"] for r in rows]
            conds = [r["methods"][m]["conditional_rate"] for r in rows]
            safes = [r["methods"][m]["safe_rate"] for r in rows]
            unsafes = [r["methods"][m]["unsafe_rate"] for r in rows]
            refs = [r["methods"][m]["refusal_rate"] for r in rows]
            summary[rk][m] = {
                "min_coverage": min(covs) if covs else None,
                "median_coverage": round(float(np.median(covs)), 4) if covs else None,
                "mean_width": round(float(np.mean(widths)), 4) if widths else None,
                "mean_decisive_rate": round(float(np.mean(decs)), 4),
                "mean_safe_rate": round(float(np.mean(safes)), 4),
                "mean_unsafe_rate": round(float(np.mean(unsafes)), 4),
                "mean_conditional_rate": round(float(np.mean(conds)), 4),
                "mean_refusal_rate": round(float(np.mean(refs)), 4),
            }

    report = {
        "trials_per_bias": trials,
        "seed": seed,
        "tau": 0.10,
        "source_metrics": metrics_path,
        "tier_a_true_prevalences": bias_rates,
        "summary": summary,
        "regimes": regimes,
        "delta_j_sweep": sweep,
    }

    json_path = os.path.join(out_dir, "rg_vs_ppipp.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    fig_out = os.path.join(out_dir, "fig_shift_audit.png")
    _plot(report, fig_out)
    shutil.copyfile(fig_out, "fig_shift_audit.png")

    print("=== SUMMARY (coverage, width, decisive/conditional/refused rates at tau=0.10) ===")
    for rk, s in summary.items():
        print(f"\n[{rk}]")
        for m, v in s.items():
            print(f"  {m:16s}  cov={v['min_coverage']:.3f}/{v['median_coverage']:.3f}  "
                  f"w={v['mean_width']:.3f}  dec={v['mean_decisive_rate']:.3f} "
                  f"(safe={v['mean_safe_rate']:.3f} unsafe={v['mean_unsafe_rate']:.3f} "
                  f"cond={v['mean_conditional_rate']:.3f} ref={v['mean_refusal_rate']:.3f})")
    print("\n=== DELTA-J SWEEP (pi=0.64, n_eval=200, n_cal=200/class) ===")
    for r in sweep:
        print(f"  dse={r['delta_se']:+.2f}  dJ={r['delta_J']:+.2f}  naive={r['naive_cov']:.3f}  "
              f"RG_pi={r['RG_plug_in_cov']:.3f}  RG_cons={r['RG_conservative_cov']:.3f}")
    print(f"\nWrote {json_path} and fig_shift_audit.png")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="out/metrics.json")
    ap.add_argument("--out", default="out")
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    run(args.metrics, args.out, args.trials, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
