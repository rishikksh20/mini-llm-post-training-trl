# Mini LLM Post training using TRL 

## Olmicro local SFT : 450M / 810M

Full-parameter post-training from the original Ai2 base on one Linux NVIDIA 8 GB GPU (Ampere or newer, BF16 supported). Reuses the raw **50K Dolci + SmolTalk + xLAM** dataset and compact text-agent protocol from the L4 experiment. No LoRA, no vision, no W&B. Both runs begin with original pretrained weights, then initialize the eight reserved rows. Native vocabulary size and embedding shapes are preserved.

## 1. Setup

Install uv if needed: https://docs.astral.sh/uv/getting-started/installation/. From the repository root:

```bash
uv sync --extra eval
uv run hf auth login
uv run python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
uv run python -m nltk.downloader punkt punkt_tab
uv run pytest -q
```

The dependency recipe follows the Ai2 model cards (torch 2.11.0, Transformers >=5.12,<5.16, flash-linear-attention 0.5.2), and uses TRL 1.16.0 as in the prior Colab recipe. The uv index selects Linux CUDA 12.8 wheels. Ensure the installed NVIDIA driver supports the chosen CUDA runtime. A working CUDA toolkit/toolchain may be needed for FLA kernels. This repo is not designed for GTX 1080 / pre-Ampere GPUs. `uv sync` will create `uv.lock`; commit it after successful resolution. No resolved lockfile or GPU execution is claimed here.

## 2. Select the model

```bash
export SFT_DATASET=YOUR_USERNAME/olmicro-hybrid-sft-50k-xlam
CFG=configs/450m.yaml
# OR: CFG=configs/810m.yaml
```

Alternatively edit the dataset in YAML. Use the same environment variable for all steps. Config contains model ID, raw dataset ID/revisions, maximum length, preparation directory, training output directory, hyperparameters and evaluation budgets.

| | 450M | 810M |
|---|---:|---:|
| Trainable parameter storage | FP32 | BF16 (model-designated FP32 parameters retained) |
| Autocast | BF16 | BF16 |
| Context | 1024 | 512 |
| Micro-batch / accumulation | 1 / 8 | 1 / 8 |
| LR | 1e-4 | 5e-5 |
| Optimizer | adamw_bnb_8bit | adamw_bnb_8bit |
| Gradient checkpointing | on | on |
| Steps | 500 | 500 |

810M FP32 weight + gradient + 8-bit Adam states alone cost ~7.54 GiB, before activations, logits or optimizer metadata. BF16 weight storage reduces memory, but updates can round away; it is not equivalent to FP32 master-weight training. Inspect loss, gradient norm and generation quality. The 512-token default is deliberately conservative, likely to exclude substantial reasoning and tool data. If a 10-step smoke run fits with headroom, try 1024, use a fresh `prepared_dir` and repeat the comparison. For cross-model ablations, use the same retained data/context and hyperparameters if feasible. The default presets do not isolate model size. No VRAM guarantee: FLA workspaces, logit tensors, CUDA context and display usage also consume memory. If OOM persists use 450M or a larger GPU; CPU optimizer offload is not implemented.

## 3. Prepare data and tokenizer (CPU)

```bash
uv run python -m sft.prepare --config "$CFG"
```

This pins HF model and dataset revisions, pulls the unchanged train/validation splits, copies the native tokenizer to a new directory, promotes `extra_id_1` through `extra_id_8` to `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<tools>`, `</tools>`. IDs are discovered and verified from the actual tokenizer. The tokens are atomic and remain visible when decoding with `skip_special_tokens=True`. Other IDs are unchanged. The compact Jinja template is bundled. No new embedding rows. No BOS is introduced. Chat EOS is native `<|im_end|>`; native PAD is retained.

Preprocessing uses assistant generation masks, includes assistant EOS and masks system/user/tool response/padding labels to -100. The already tokenized `input_ids` and `labels` are passed unchanged into TRL through a custom collator. Ambiguous tool targets, overlength samples and incompatible raw rows are excluded only at preparation time; no mid-trajectory truncation. Checks include exact vocabulary, save/reload, synthetic reasoning and tool prefixes, supervised EOS and tool-result masking. Prefix mismatches are fatal rather than silently discarded. Report retained counts and tokens per source before training. The prepared validation set is a deterministic sample of up to 200 accepted examples; set `eval_limit: null` for all retained validation rows. The previous tokenized dataset cache cannot be reused.

```text
artifacts/450m-1024/   # or 810m-512
  tokenizer/         # modified tokenizer + promotion_records.json
  dataset/           # Arrow DatasetDict
  manifest.json      # exact source SHAs and hashes
  statistics.json    # source-level retained/rejected counts
  rejected.jsonl     # row IDs + rejection reason
```

Preparation refuses to overwrite existing folders; rerun with a new path if settings change. Failed scratch directories are retained for debugging. Source data remains unchanged. Agentic tool messages are supported by the template, but the 50K mixture has no dedicated multi-turn tool execution supervision.

## 4. Pre-training baseline

```bash
uv run python -m sft.benchmark --config "$CFG" --stage pre
```

Baseline = original base after reserved-row mean initialization, before optimizer updates. This is the fair protocol-matched baseline, not a raw native completion benchmark. Uses the same tokenizer, template, system/tool schema, thinking settings, BF16 eval dtype and greedy decoding (`use_cache=False`) as post-training. This intentionally works around the repetitive cached generation previously observed in the 1.4B model; the underlying cache bug is not repaired. It may or may not affect these model sizes, and uncached evaluation is slow.

Default quick suite uses first 20 examples per task. Set `benchmark.limit: null` before starting pre evaluation for full sets. Both stages save identical frozen cases (including HF data revisions), generation budgets and package versions, so the post stage refuses a changed protocol. A limit of 20 is a debugging subset, not a published full benchmark score. To retry a failed evaluation move/delete only the incomplete `pre` or `post` subdirectory; frozen cases remain unchanged. Use `--out` for separate benchmark studies.

| Suite | Metric | Thinking |
|---|---|---|
| instruct | 40 synthetic constraint cases, exact/compliance | off |
| format | 40 synthetic JSON, XML, CSV cases; validity and exact content | off |
| tools | 40 synthetic cases; calls, arguments, parallel calls, abstention | off |
| IFEval | google/IFEval, original lm-eval strict/loose scorer, prompt and instruction accuracy | off |
| MATH-500 | HuggingFaceH4/MATH-500, Math-Verify symbolic answer match | on |
| GSM8K | openai/gsm8k, zero-shot, Math-Verify numeric answer match | on |
| Held-out SFT | assistant-token-weighted NLL, perplexity, accuracy | teacher forced |

Instruct/format/tools are local diagnostic suites, not published benchmark scores. IFEval uses the lm-eval scoring function directly, not the entire harness generation path; MATH-500/GSM8K use the repo's own chat prompts and fixed generation budgets. Scores can differ from published leaderboards. No benchmark contamination audit performed. For reasoning, the supplied prompt ends in `<think>` and output must close it once before final scoring. An empty reasoning block is still syntactically valid; this metric does not measure reasoning quality. Generated tokens, EOS and thinking syntax rate are also saved. Increase math budget for long reasoning before creating the frozen evaluation; never change budgets between pre and post. A missing EOS may indicate truncation. The eval context cap (4096) is independent of training context; no benchmark prompt is silently truncated.

## 5. Full SFT

Smoke test a few optimizer steps in a separate run directory, then start fresh from base. GPU processes must finish between preparation, evaluation and training.

```bash
uv run python -m sft.train --config "$CFG" --steps 10 --output runs/smoke
uv run python -m sft.train --config "$CFG"
```

For stronger memory testing, use a longer smoke run that sees long examples; even a successful smoke run is not a guarantee. If OOM, exit Python to release VRAM, lower max_length and reprepare in a new directory. 450M may also require 512 on some systems. Do not treat an OOM-truncated run as a comparable baseline.

All base weights are trainable. Both input and output rows of promoted tokens are initialized independently from their constituent BPE vectors (only once for a tied matrix). The optimizer is initialized fresh. The same base initialization is used for pre evaluation. Dynamic padding, no packing, gradient checkpointing, 3% warmup, cosine schedule, weight decay 0.01, norm clipping 1.0. Training max steps = 500 by default; `--steps -1` runs the configured number of epochs. The checkpoint cadence is 100 steps, latest two retained, final checkpoint separately saved. Use `--resume` only for an interrupted run with the same schedule/config; extending a completed cosine schedule requires a new training design. Resume is not used for the smoke test's weights.

```bash
uv run python -m sft.train --config "$CFG" --resume
# or start a fresh full-epoch experiment with a new output directory
uv run python -m sft.train --config "$CFG" --steps -1 --output runs/full-epoch
```

Use `--checkpoint runs/full-epoch/final` in the subsequent post benchmark if you change output directory. Checkpoint directories contain model and tokenizer files, optimizer/scheduler state (intermediate trainer checkpoints), and final provenance. Budget disk space: FP32 weights + gradients during training, checkpoints store weights and optimizer states. Several GB per checkpoint, plus HF caches, uv environment and prepared Arrow data. Keep 20–40 GB free or more for larger experiments.

## 6. TensorBoard

In a separate terminal (same repository):

```bash
uv run tensorboard --logdir runs --port 6006
```

Open http://localhost:6006. Loss, eval loss, LR, grad norm, token metrics (if exposed by TRL) and cumulative GPU peak allocated/reserved GiB. GPU peaks are PyTorch allocator metrics, not total device usage. Metrics are also appended to `metrics.jsonl`, with `log_history.json`, `train_metrics.json`, `eval_metrics.json`, and `run_config.json`. No W&B required.

## 7. Post-training evaluation and comparison

```bash
uv run python -m sft.benchmark --config "$CFG" --stage post
# select the path corresponding to your chosen model:
uv run python -m sft.compare runs/450m-benchmark/pre/results.json \
  runs/450m-benchmark/post/results.json --csv runs/450m-comparison.csv
```

For 810M substitute `810m-benchmark` and `810m-comparison.csv`. Pre/post output is kept outside the training output directory. Inspect individual generation JSONL logs, not just aggregate scores. Intermediate checkpoints may also be evaluated with `--checkpoint runs/450m/checkpoint-100` and a separate benchmark output root initialized by a matching pre evaluation (or copy the frozen manifest into it). Comparisons require identical manifests and sample counts. Positive delta is favorable for accuracy, negative for NLL/perplexity. Token-level NLL does not directly measure task success. Compare same protocol and data within a model; for cross-model comparisons, ensure held-out examples match.

## 8. Repository map

```text
configs/{450m,810m}.yaml    # experiment settings
templates/chat_template.jinja  # compact text-only agent template
sft/common.py             # config, provenance, GPU check
sft/tokenizer.py          # reserved-slot promotion + native vocabulary validation
sft/formatting.py         # raw schema normalization, template, masks, preflight
sft/prepare.py            # download, encode, retain/report, save
sft/model.py              # initialized original base and token config
sft/collator.py           # label-preserving padding
sft/train.py              # TRL full SFT + TensorBoard + checkpointing
sft/benchmark.py          # frozen pre/post suite + heldout metrics
sft/bench_cases.py        # deterministic local diagnostic cases
sft/compare.py            # paired result table + CSV
tests/test_pipeline.py    # local synthetic checks
```

## 9. Verification status

Local syntax compilation and three synthetic pytest tests passed (Jinja rendering/text prefixes, schema normalization, label padding, scoring and reasoning parsing). Actual HF tokenizer promotion, token-level preflight, full dependency resolution, dataset pull, GPU training, and benchmark execution require your environment and have not been run here. Runtime assertions intentionally fail if a native tokenizer differs from assumptions. Record `uv.lock` and measured VRAM after a successful run. Use only trusted custom model code, pinned by revision.

References: [Olmicro 450M](https://huggingface.co/allenai/olmicro-450m-base), [Olmicro 810M](https://huggingface.co/allenai/olmicro-810m-base), [TRL SFT Trainer](https://huggingface.co/docs/trl/main/sft_trainer), [IFEval scoring](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/ifeval).
