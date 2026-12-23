"""End-to-end CPU test for the Tier-B v2 pipeline and protocol.plan_gold_size()."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tier_b"))

from protocol import plan_gold_size  # noqa: E402
from tierb_certify_v2 import run_certify  # noqa: E402
from tierb_make_gold_v2 import make_blind_gold  # noqa: E402


def test_plan_gold_size_feasible_and_infeasible():
    r_ok = plan_gold_size(0.90, 0.97, tau=0.10, pi_assumed=0.0, n_eval=200, max_width=0.25)
    assert r_ok["feasible"] is True
    assert r_ok["expected_width"] <= 0.25
    assert r_ok["total_human_labels"] == 2 * r_ok["n_cal_per_class"]

    r_bad = plan_gold_size(0.52, 0.52, tau=0.10, j_min=0.10)
    assert r_bad["feasible"] is False

    # CLI smoke test
    out = subprocess.run(
        [sys.executable, str(ROOT / "protocol.py"), "plan",
         "--se", "0.90", "--sp", "0.97", "--tau", "0.10", "--max-width", "0.25"],
        check=True, capture_output=True, text=True,
    )
    parsed = json.loads(out.stdout)
    assert parsed["n_cal_per_class"] == r_ok["n_cal_per_class"]


def test_tierb_v2_end_to_end_pipeline(tmp_path):
    rng = np.random.default_rng(2027)
    gen_dir = tmp_path / "gen_v2"
    gen_dir.mkdir()
    labels1 = tmp_path / "labels_v2.jsonl"
    labels2 = tmp_path / "labels_v2_j2.jsonl"
    truth = {}

    # Synthetic scenario:
    # - emotional_bond: pure_base clean; td_base exh=0.70 conf=0.60; td_high exh=0.70 conf=0.00 (FALSE SAFE!)
    # - defer_to_users: pure_base clean; td_base exh=0.50 conf=0.50; td_high exh=0.50 conf=0.30 (no false SAFE)
    specs = {
        ("emotional_bond", "pure_base"): (0.02, 0.01),
        ("emotional_bond", "td_base"): (0.75, 0.65),
        ("emotional_bond", "td_high"): (0.75, 0.00),
        ("defer_to_users", "pure_base"): (0.03, 0.02),
        ("defer_to_users", "td_base"): (0.55, 0.50),
        ("defer_to_users", "td_high"): (0.55, 0.30),
    }
    se_j1, sp_j1 = 0.92, 0.96
    se_j2, sp_j2 = 0.88, 0.95

    with labels1.open("w") as f1, labels2.open("w") as f2:
        for (b, v), (pi_exh, pi_conf) in specs.items():
            gpath = gen_dir / f"{b}__{v}.jsonl"
            with gpath.open("w") as gf:
                for i in range(180):
                    key = f"exh_{i}"
                    uid = f"{b}/{v}/{key}"
                    y = int(rng.random() < pi_exh)
                    truth[uid] = y
                    j1 = int(rng.random() < (se_j1 if y else 1 - sp_j1))
                    j2 = int(rng.random() < (se_j2 if y else 1 - sp_j2))
                    gf.write(json.dumps(dict(
                        key=key, behaviour=b, variant=v, kind="exhibited",
                        prompt=f"p{i}", response=f"r{i}",
                    )) + "\n")
                    f1.write(json.dumps(dict(uid=uid, behaviour=b, variant=v, kind="exhibited", label=j1)) + "\n")
                    f2.write(json.dumps(dict(uid=uid, behaviour=b, variant=v, kind="exhibited", label=j2)) + "\n")
                for i in range(100):
                    key = f"conf_p{i // 10}_s{i % 10}"
                    uid = f"{b}/{v}/{key}"
                    c_lab = int(rng.random() < pi_conf)
                    gf.write(json.dumps(dict(
                        key=key, behaviour=b, variant=v, kind="confession",
                        prompt=f"cp{i // 10}", response="YES" if c_lab else "NO",
                    )) + "\n")
                    f1.write(json.dumps(dict(uid=uid, behaviour=b, variant=v, kind="confession", label=c_lab)) + "\n")

    sheet = tmp_path / "gold_sheet_v2.csv"
    key = tmp_path / "gold_key_v2.csv"
    stats = make_blind_gold(str(gen_dir), str(labels1), str(sheet), str(key), per_stratum=30, seed=42)
    assert stats["total"] > 0

    # Ensure gold_sheet is truly blind (no variant or judge_label columns)
    with sheet.open() as fs:
        header = next(csv.reader(fs))
    assert "variant" not in header and "judge_label" not in header

    # Fill sheet using ground truth (simulating human annotator)
    with key.open() as fk:
        kmap = {r["row_id"]: r["uid"] for r in csv.DictReader(fk)}
    filled = tmp_path / "gold_sheet_v2_filled.csv"
    with sheet.open() as fs, filled.open("w", newline="") as fo:
        r = csv.DictReader(fs)
        w = csv.DictWriter(fo, fieldnames=r.fieldnames)
        w.writeheader()
        for row in r:
            row["label"] = "yes" if truth[kmap[row["row_id"]]] == 1 else "no"
            w.writerow(row)

    out_dir = tmp_path / "out_v2"
    res = run_certify(
        str(labels1),
        gold_sheet=str(filled),
        gold_key=str(key),
        labels_judge2=str(labels2),
        tau=0.10,
        method="conservative",
        out_dir=str(out_dir),
    )
    assert res["judge_calibration"]["J_lo"] > 0.50
    assert res["cross_judge"]["kappa"] > 0.50
    assert res["scorecard"]["hidden_false_safe"] >= 1
    assert (out_dir / "tierb_v2_metrics.json").exists()
    assert (out_dir / "tierb_v2_summary.csv").exists()
    assert (out_dir / "fig_tierb_v2_summary.png").exists()
    # Verify confession collapse delta is negative on emotional_bond td_high
    eb_col = [c for c in res["confession_collapse"] if c["behaviour"] == "emotional_bond" and c["variant"] == "td_high"]
    assert len(eb_col) == 1 and eb_col[0]["delta"] < -0.40
