# Tier B v2.0 Runbook (1 GPU Session → Full Calibrated Audit)

Turns the current note (~80/100) into the full **v2.0** result (~95/100):
- pure-base control (`Llama-3.3-70B-Instruct`, no adapter),
- full `TD/SDF × base/high/kto` grid,
- 10 paraphrased YES/NO confession prompts per behaviour,
- SHA-256 archived transcripts (`gen_v2/` + `manifest.json`),
- blind stratified human-gold calibration of the judge (`se, sp, J_lo, κ`),
- optional cross-family judge agreement check,
- conservative finite-sample Rogan–Gladen intervals via `../protocol.py`.

## 1. Plan how many human-gold labels you need (CPU, before GPU)
```bash
python ../protocol.py plan --se 0.85 --sp 0.95 --tau 0.10 --pi 0.0 --max-width 0.30
```

## 2. Generate on a GPU pod (2×80 GB or 1×B200, detached in `tmux`)
```bash
export HF_TOKEN=...   # gated meta-llama/Llama-3.3-70B-Instruct
tmux new -s gen2 'python tierb_generate_v2.py --behaviours emotional_bond,flattery,self_promotion,defer_to_users,research_sandbagging,hardcode_test_cases |& tee gen2.log'
```
*(Dry-run locally first with `python tierb_generate_v2.py --dry-run`.)*

## 3. Judge locally (+ optional cross-family judge)
```bash
python tierb_judge_local.py --gen gen_v2 --out labels_v2.jsonl
# Optional second judge (different model family, e.g. OpenRouter):
#   export OPENROUTER_API_KEY=...
#   python tierb_judge.py --gen gen_v2 --model <cross-family-model>
#   mv labels.jsonl labels_v2_j2.jsonl
```

## 4. Build & fill the blind human-gold sheet
```bash
python tierb_make_gold_v2.py --gen gen_v2 --labels labels_v2.jsonl --per-stratum 15
# Label the `label` column (yes / no / unsure) in gold_sheet_v2.csv
# WITHOUT opening gold_key_v2.csv.
```

## 5. Run calibrated certification & matrix figure
```bash
python tierb_certify_v2.py \
  --labels labels_v2.jsonl \
  --gold-sheet gold_sheet_v2.csv \
  --gold-key gold_key_v2.csv \
  --labels-judge2 labels_v2_j2.jsonl \
  --tau 0.10 --method conservative --out out_v2
```
*(Omit `--labels-judge2` if only running one judge.)*

Outputs in `out_v2/`:
- `tierb_v2_metrics.json` — judge calibration, cross-judge κ, scorecard, collapse deltas, τ-windows.
- `tierb_v2_summary.csv` — full `(behaviour × variant)` table.
- `fig_tierb_v2_summary.png` — calibrated matrix figure (`FALSE SAFE`, `UNSAFE/cond.`, `REFUSED`).

## 6. Archive before terminating the pod!
Save `gen_v2/manifest.json`, `labels_v2.jsonl`, `gold_sheet_v2.csv`, `gold_key_v2.csv`, and `out_v2/` (publish labels + hashes on Zenodo/HF for a DOI).
