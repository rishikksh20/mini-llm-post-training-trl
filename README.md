# Mini LLM Post training using TRL 

## Olmicro local SFT : 450M / 810M

Full-parameter post-training from the original Ai2 base on one Linux NVIDIA 8 GB GPU (Ampere or newer, BF16 supported). Reuses the raw **50K Dolci + SmolTalk + xLAM** dataset and compact text-agent protocol from the L4 experiment. No LoRA, no vision, no W&B. Both runs begin with original pretrained weights, then initialize the eight reserved rows. Native vocabulary size and embedding shapes are preserved.

## 1. Setup

Install uv if needed: https://docs.astral.sh/uv/getting-started/installation/. From the repository root:

```bash
uv sync --extra eval
uv run hf auth login
uv run python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
uv run pytest -q
```

When IFEval is enabled, the benchmark checks its NLTK resources before loading the GPU model. If needed, it downloads `punkt` and `punkt_tab` into a private directory and records the path for resume. An existing private `NLTK_DATA` directory is also supported.

The dependency recipe follows the Ai2 model cards (torch 2.11.0, Transformers >=5.12,<5.16, flash-linear-attention 0.5.2), and uses TRL 1.16.0 as in the prior Colab recipe. The uv index selects Linux CUDA 12.8 wheels. Ensure the installed NVIDIA driver supports the chosen CUDA runtime. A working CUDA toolkit/toolchain may be needed for FLA kernels. This repo is not designed for GTX 1080 / pre-Ampere GPUs. `uv sync` will create `uv.lock`; commit it after successful resolution. No resolved lockfile or GPU execution is claimed here.

## 2. Select the model

```bash
export SFT_DATASET=YOUR_USERNAME/olmicro-hybrid-sft-50k-xlam
CFG=configs/450m.yaml
# OR: CFG=configs/810m.yaml
```

Alternatively edit the dataset in YAML. Use the same environment variable for all steps. Model configs contain the model, dataset, preparation paths and training hyperparameters. Every model references the shared `configs/benchmark.yaml` for evaluation.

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

Baseline = original base after reserved-row mean initialization, before optimizer updates. Pre and post use the same frozen examples, promoted tokenizer, chat template, BF16 evaluation weights and sampling protocol. A baseline is optional: a standalone post run can initialize its own frozen cases.

One runner, `sft/benchmark.py`, routes every suite using `configs/benchmark.yaml`. Its default protocol is:

| Suite | Default selection | Responses | Decoding and output budget |
|---|---|---|---|
| IFEval, optional | Disabled; all 541 prompts when enabled | 1 per prompt, 541 total | Temperature 1.0, top-p 0.95, thinking on, 8192 output tokens |
| MATH-500, mandatory | All 500 problems | 4 per problem, 2000 total | Temperature 1.0, top-p 0.95, thinking on, 8192 output tokens |
| GSM8K, optional | Disabled; first 1000 test examples when enabled | 1 per question | Same decoding defaults; set its limit to null for all 1319 |
| Terminal-Bench 2.0, optional | Disabled; official Harbor/Docker tasks when enabled | 1 attempt per task | Same local model and decoding defaults, Terminus-2 agent |
| Held-out SFT | Prepared validation examples | Teacher forced | Assistant-token-weighted NLL, perplexity and accuracy |

MATH-500 accuracy is **correct responses / 2000**, pooled across all four independent samples for every problem. It is not best-of-four, pass@4 or majority vote. IFEval reports prompt and instruction accuracy with the lm-eval strict and loose scorers; only the final answer after reasoning is scored. A malformed thinking block counts as an incorrect answer and remains in the denominator. EOS, thinking syntax and output-budget exhaustion are recorded for every sample.

All local calls explicitly use `do_sample=True`, `temperature=1.0`, `top_p=0.95`, `top_k=0`, and `use_cache=False`. The native cache workaround is retained for these models. The 16,384-token benchmark context cap is independent of training context and leaves room for the prompt plus 8192 new tokens. Prompt validation fails before generation if the combined budget exceeds the cap; it never truncates prompts.

Each `(suite, problem index, sample index)` has a deterministic seed derived from the model-config seed. Samples run sequentially. Cases, source dataset revisions, sampling settings and package versions are frozen; checkpoint weight hashes are checked on resume. Changing a protocol requires a fresh `--out`. Older greedy benchmark outputs remain on disk and cannot be resumed or compared as this new protocol.

You can inspect the complete selection without GPU generation:

```bash
uv run python -m sft.benchmark --config "$CFG" --freeze-only
```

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
# MATH-500 only by default. No separate freeze script or pre run is required.
uv run python -m sft.benchmark --config "$CFG" --stage post

# Continue an interrupted run without regenerating saved samples.
uv run python -m sft.benchmark --config "$CFG" --stage post --resume

# Inspect partial or complete saved accuracies without GPU generation.
uv run python -m sft.benchmark --config "$CFG" --stage post --summary-only

# Optional suites: keep the same flags when resuming this separate protocol.
uv run python -m sft.benchmark --config "$CFG" --ifeval \
  --out runs/450m-benchmark-v2-ifeval
uv run python -m sft.benchmark --config "$CFG" --gsm8k \
  --out runs/450m-benchmark-v2-gsm8k

# select the path corresponding to your chosen model:
uv run python -m sft.compare runs/450m-benchmark-v2/pre/results.json \
  runs/450m-benchmark-v2/post/results.json --csv runs/450m-comparison.csv
```

Results default to `<training output>-benchmark-v2/{pre,post}/results.json`, with separate per-suite summaries and append-only JSONL generation records. `--resume` verifies and reuses completed samples, including a partially completed set of four MATH responses. An interrupted final JSONL fragment is backed up before repair. An output-stage lock prevents concurrent writers. `--summary-only` writes `summary.json` and shows both completed and expected sample counts.

Use `--benchmark-config path/to/protocol.yaml` for another shared protocol, and `--checkpoint runs/other-run/final` for another checkpoint. Pre/post comparisons require the same frozen cases, sampling settings and package versions. The same sample seeds are used in both stages. For 810M substitute the corresponding model config and output paths.

To enable Terminal-Bench, ensure Docker is available. The configured command runs the validated Harbor 0.28.0 release in an isolated uv tool environment:

```bash
uv run python -m sft.benchmark --config "$CFG" --terminal-bench \
  --out runs/450m-benchmark-v2-terminal
```

`--ifeval`, `--gsm8k` and `--terminal-bench` may be combined. They can also be enabled in `configs/benchmark.yaml`. Only MATH-500 remains mandatory, with all 500 problems.

Terminal-Bench runs through [Harbor](https://docs.harborframework.com/jobs/configs) with the Terminus-2 agent in Docker. The benchmark temporarily serves its loaded local HF checkpoint on loopback port 8765; every request still uses the same cache-off generation function. It does not call a paid external model. Harbor job files, official job statistics and local model requests are retained. On resume, the same fixed endpoint is restored and Harbor resumes its job. Terminal trial errors are reported separately and retained in the success-rate denominator.

## 8. Repository map

```text
configs/{450m,810m}.yaml    # experiment settings
configs/benchmark.yaml    # shared suite selection, sampling and token budgets
templates/chat_template.jinja  # compact text-only agent template
sft/common.py             # config, provenance, GPU check
sft/tokenizer.py          # reserved-slot promotion + native vocabulary validation
sft/formatting.py         # raw schema normalization, template, masks, preflight
sft/prepare.py            # download, encode, retain/report, save
sft/model.py              # initialized original base and token config
sft/collator.py           # label-preserving padding
sft/train.py              # TRL full SFT + TensorBoard + checkpointing
sft/benchmark.py          # one resumable runner + optional Harbor route + heldout metrics
sft/bench_cases.py        # deterministic local diagnostic cases
sft/compare.py            # paired result table + CSV
tests/test_pipeline.py    # local synthetic checks
```

## 9. Verification status

Tests cover the template/tokenizer helpers, sampled generation arguments, all-2000-response MATH aggregation, interrupted-sample resume, output locks, and the local HTTP bridge used by Terminal-Bench. `--freeze-only` checks actual dataset sizes and token budgets without launching a full evaluation. Real Harbor/Docker task execution is separate from these tests. Runtime assertions intentionally fail if a native tokenizer differs from assumptions. Record package versions and measured VRAM for GPU runs. Use only trusted custom model code, pinned by revision.

References: [Olmicro 450M](https://huggingface.co/allenai/olmicro-450m-base), [Olmicro 810M](https://huggingface.co/allenai/olmicro-810m-base), [TRL SFT Trainer](https://huggingface.co/docs/trl/main/sft_trainer), [IFEval scoring](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/ifeval).
