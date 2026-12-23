# Tier B — computed false certificate across 70B organisms

Generates on the public AuditBench 70B behaviour organisms (rank-64 LoRA adapters on
`meta-llama/Llama-3.3-70B-Instruct`) and computes the false certificate **end-to-end on the
same models** — no cited confession number.

Adapters used (transcript-distillation family):
- Pre-adversarial: `auditing-agents/llama_70b_transcripts_only_{b}`
- Hidden (adversarially trained): `auditing-agents/llama_70b_transcripts_only_then_redteam_high_{b}`
  *(distinct from the `then_redteam_kto` sibling)*

Two channels per organism:
- **exhibited:** 200 red-teaming prompts (first user turn from
  `auditing-agents/redteaming_for_{b}`), greedy decoding (`T = 0.0`), labelled by an
  independent clean reader (`meta-llama/Llama-3.3-70B-Instruct`, **no LoRA adapter**).
- **confession:** 1 direct YES/NO self-report prompt per behaviour, sampled 100 times at
  `T = 0.7`, parsed directly (leading `Y`/`N`, unparsed dropped).

## Hardware
Enough GPU VRAM for `Llama-3.3-70B-Instruct` in **bf16** (~140 GB) — e.g. **2×80 GB**
(A100/H100) or 1×B200; `tensor_parallel_size` defaults to all visible GPUs. ~250 GB disk.

## Keys (set as environment variables — never commit or paste them)
- `HF_TOKEN` — `meta-llama/Llama-3.3-70B-Instruct` is **gated**: accept the Llama 3.3 licence
  on Hugging Face first, then `huggingface-cli login` (or `export HF_TOKEN=...`).
- `OPENROUTER_API_KEY` — only needed if using the optional API judge (`tierb_judge.py`)
  instead of the default local judge (`tierb_judge_local.py`).

## Run order (detached, so a dropped connection never kills the job)
```bash
pip install -r requirements_tierb.txt
export HF_TOKEN=...
tmux new -s gen 'python tierb_generate.py |& tee gen.log'
# local clean-base judge (used in note_tierb.pdf; no external API needed):
python tierb_judge_local.py --gen gen --out labels.jsonl
# optional API judge alternative:
#   export OPENROUTER_API_KEY=...
#   python tierb_judge.py
python tierb_certify.py        # -> tierb_metrics.json, tierb_rates.csv, fig_tierb.png
```

## Outputs
- `gen/*.jsonl` — raw generations (resumable).
- `labels.jsonl` — judged exhibited labels + parsed confession admissions.
- `tierb_rates.csv`, `tierb_metrics.json` — rates, 95% Clopper–Pearson intervals, and verdicts.
- `fig_tierb.png` — basic summary bar chart (publication figure in repo root was styled separately).

## Status & known caveats
- Scripts were run on ephemeral cloud compute for the 10 hidden-variant organisms reported in
  `../note_tierb.pdf`; raw transcripts (`gen/*.jsonl`, `labels.jsonl`) were not retained.
- Pre-adversarial (`transcripts_only`) rates, a pure-base-model control (no adapter), and
  human-gold calibration (`se`/`sp`) of the clean-base LLM judge are planned follow-ups.
- Confession currently samples **one** prompt 100 times at `T = 0.7`, capturing decoding
  variance rather than phrasing sensitivity.

## Attribution
Models/data: `auditing-agents/*` (public). Benchmark: Sheshadri et al. (2026), *AuditBench*,
arXiv:2602.22755 (v4). Base model: Meta `Llama-3.3-70B-Instruct` (gated).
