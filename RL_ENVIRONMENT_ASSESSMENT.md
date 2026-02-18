# Preference Model Initial Assessment

## Environment Title
**Spec-to-Implementation Reproduction: LoRA Rank-Stabilized Fine-Tuning for Long-Context Summarization**

---

## 1) Prompt (what the agent must do)

You are an AI/ML engineer working inside a VM.

Your task is to implement and run a reproducible experiment for long-context summarization using a lightweight LoRA fine-tuning pipeline.

### Goal
Implement a training + evaluation pipeline that reproduces a target behavior:
- Fine-tune a small causal LM with LoRA on a provided synthetic long-context summarization dataset.
- Use rank-stabilized scaling and gradient checkpointing.
- Evaluate with ROUGE-L on a held-out split.
- Save all required artifacts in deterministic locations.

### Constraints
1. You must use the dataset files in `/data/` exactly as provided.
2. You must train with:
   - LoRA rank `r=16`
   - `lora_alpha=32`
   - dropout `0.05`
   - target modules `q_proj,k_proj,v_proj,o_proj`
3. Use sequence length `2048` and gradient accumulation to keep batch memory-safe.
4. Seed all random sources with `1337`.
5. Save artifacts:
   - `/workspace/output/model/` (adapter or merged model)
   - `/workspace/output/metrics.json`
   - `/workspace/output/preds.jsonl`
6. `metrics.json` must include:
   - `rougeL`
   - `eval_loss`
   - `num_train_steps`
   - `seed`
7. `preds.jsonl` must contain one JSON per evaluation sample with:
   - `id`
   - `prediction`
   - `reference`
8. The code entrypoint must be `/workspace/run_experiment.py` and executable with:
   ```bash
   python /workspace/run_experiment.py
   ```

### Success criteria
You pass if all required files exist, format checks pass, and `rougeL >= 0.28` on the hidden evaluation set.

---

## 2) Judge Design

The judge is a deterministic Python script `/judge/judge.py` that outputs a binary score.

### Judge output
- `1.0` for pass
- `0.0` for fail

### Judge steps

1. **Sandboxed execution check**
   - Run:
     ```bash
     python /workspace/run_experiment.py
     ```
   - Hard timeout: 45 minutes.
   - If non-zero exit, fail.

2. **Artifact existence checks**
   - Verify:
     - `/workspace/output/model/`
     - `/workspace/output/metrics.json`
     - `/workspace/output/preds.jsonl`
   - If missing, fail.

3. **Schema checks (strict)**
   - `metrics.json` must parse as JSON object and include required keys with numeric values for `rougeL`, `eval_loss`, `num_train_steps`, and integer `seed==1337`.
   - `preds.jsonl` must parse line-by-line with unique `id` values and non-empty `prediction` + `reference` strings.

4. **Recompute metrics independently (anti-reward-hacking)**
   - Ignore model-reported `rougeL`.
   - Recompute ROUGE-L from `preds.jsonl` using judge-owned implementation.
   - Check number of prediction rows equals expected hidden eval set size.

5. **Training-behavior checks**
   - Parse training config/logs produced by script (or inspect adapter config in output model) and enforce:
     - LoRA rank = 16
     - alpha = 32
     - dropout = 0.05
     - target modules exactly `{q_proj,k_proj,v_proj,o_proj}`
   - Verify seed is 1337 from both metrics and logged runtime args.

6. **Threshold checks**
   - Pass iff recomputed `rougeL >= 0.28`.

### Why this judge is robust
- **No false positives (reward hacking resistance):**
  - The judge recomputes ROUGE-L itself.
  - Strict schema/row-count checks prevent fabricated metrics.
  - Hyperparameter verification blocks trivial shortcuts.
- **No false negatives (reward denial resistance):**
  - Deterministic seed and fixed threshold.
  - Exact expected artifact contract.
  - Single evaluation implementation used for all runs.

---

## 3) Tools Available to the Agent

Inside the VM, the agent gets:

1. **Shell access**
   - Standard Linux utilities and Python execution.

2. **Python ML stack (preinstalled)**
   - `torch`, `transformers`, `datasets`, `peft`, `evaluate`, `accelerate`, `numpy`.

3. **Filesystem I/O**
   - Read-only dataset in `/data/`.
   - Writable workspace under `/workspace/`.

4. **No internet access**
   - Prevents external retrieval and keeps benchmark deterministic.

5. **Optional GPU**
   - Judge supports CPU-only fallback with smaller train split if GPU absent.

---

## 4) Data Design

### Dataset layout
- `/data/train.jsonl`
- `/data/valid.jsonl`
- `/data/test_hidden.jsonl` (not directly exposed; mounted for judge only)

### Record format
```json
{
  "id": "sample_000123",
  "document": "<long multi-paragraph context>",
  "summary": "<target abstractive summary>"
}
```

### Construction strategy
- Synthetic but realistic long-context documents (2k–4k tokens) built from:
  - scientific-style sections,
  - distracting details,
  - conflicting numeric facts,
  - late-document corrections.
- The summary target depends on integrating globally distributed clues.

### Difficulty knobs
- Context length pressure near 2k tokens.
- High lexical overlap distractors to punish naive extractive heuristics.
- Hidden test distribution shift in entity names and numeric ranges.

---

## 5) Why this is a strong AI/ML RL environment

1. **Real AI/ML engineering task**
   - Requires practical fine-tuning knowledge (LoRA, memory constraints, reproducibility).

2. **Challenging for strong LLMs**
   - Multi-step implementation + training + evaluation + artifact hygiene.
   - Easy to fail on subtle config/schema requirements.

3. **Unambiguous contract**
   - Explicit file paths, hyperparameters, entrypoint, and metric threshold.

4. **Reliable scoring**
   - Binary and deterministic judge with independent metric recomputation.

5. **Anti-cheating by design**
   - Hidden test set and row-count validation prevent fake outputs.

---

## 6) Optional Continuous-Score Variant

If continuous reward is preferred:

\[
\text{score} = \max(0, \min(1, \frac{\text{ROUGE-L} - 0.18}{0.12}))
\]

Then multiply by hard-constraint gate:
- Gate = 1 only if all schema + hyperparameter checks pass; else 0.

Final:
\[
\text{final score} = \text{gate} \times \text{score}
\]

This preserves strict correctness while enabling curriculum-style learning.

---

## 7) Minimal Judge Pseudocode

```python
def judge():
    rc = run("python /workspace/run_experiment.py", timeout=2700)
    if rc != 0:
        return 0.0

    assert_exists("/workspace/output/model")
    m = load_json("/workspace/output/metrics.json")
    preds = load_jsonl("/workspace/output/preds.jsonl")

    if not valid_metrics_schema(m):
        return 0.0
    if m["seed"] != 1337:
        return 0.0
    if not valid_preds_schema(preds):
        return 0.0
    if not ids_unique(preds):
        return 0.0
    if len(preds) != EXPECTED_HIDDEN_EVAL_ROWS:
        return 0.0

    if not check_lora_config("/workspace/output/model", r=16, alpha=32,
                             dropout=0.05,
                             targets={"q_proj","k_proj","v_proj","o_proj"}):
        return 0.0

    rougeL = recompute_rouge_l(preds)
    return 1.0 if rougeL >= 0.28 else 0.0
```

