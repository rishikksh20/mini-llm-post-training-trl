# OLMicro data, training, and inference audit

The saved dataset preparation preserves assistant targets, but length filtering substantially changes the training mix. The original trainer samples shuffled **examples**, so large sources contribute more examples and long answers contribute more supervised tokens. The main benchmark bottleneck was full-prefix recomputation for every generated token. On this workspace, the saved 450M checkpoint's native hybrid cache passed a short CPU FP16 parity check. CUDA and vLLM measurements remain pending because the NVIDIA driver is unavailable in this session.

## Config and data

The audit used the cached Hugging Face revisions and the prepared Arrow files for 450M at 1,024 tokens and 275M at 4,096 tokens. I reconstructed the seeded row order, matched `rejected.jsonl` IDs, and joined the accepted rows back to the original metadata. The matched row and token totals agree with the saved statistics. There was no local prepared artifact for 810M, 1.4B, or 2.7B.

| Prepared profile | Raw train | Retained train | Overlength | Other rejects | Median / p90 / p99 tokens | Supervised / input tokens |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 450M, 50K corpus | 49,000 | 30,535 (62.3%) | 18,191 | 274 | 355 / 826 / 1,004 | 6.61M / 12.69M (52.0%) |
| 275M, 200K corpus | 196,000 | 162,024 (82.7%) | 33,510 | 466 | 709 / 2,202 / 3,803 | 103.58M / 161.12M (64.3%) |

The 450M prepared directory used by the main config points to the smoke-preparation artifact and contains the full retained training split. The smoke flag limits optimizer steps. Validation keeps 200 of 1,000 raw rows for 450M and 500 of 4,000 for 275M. Those validation caps sample eligible examples in seeded order without a source quota. The 275M validation sample has one knowledge-agent row.

| Source | 450M raw → retained | 450M share of supervised tokens | 275M raw → retained | 275M share of supervised tokens |
| --- | ---: | ---: | ---: | ---: |
| Dolci Instruct, no tools | 11,760 → 10,026 | 34.5% | 39,200 → 39,026 | 13.0% |
| Dolci Think | 9,800 → 1,439 | 13.1% | 39,200 → 16,874 | 23.9% |
| SmolTalk Magpie | 8,820 → 1,503 | 15.0% | 32,144 → 32,009 | 37.3% |
| SmolTalk system chats | 3,920 → 3,305 | 18.4% | 9,800 → 9,798 | 4.4% |
| SmolTalk constraints | 4,900 → 4,891 | 9.4% | 14,700 → 14,700 | 1.8% |
| SmolTalk everyday conversations | 1,960 → 1,742 | 3.1% | 2,156 → 1,915 | 0.2% |
| xLAM function calling | 7,840 → 7,629 | 6.5% | 29,400 → 29,340 | 1.6% |
| Nemotron tool calling | — | — | 23,520 → 18,252 | 17.7% |
| Nemotron knowledge agent | — | — | 5,880 → 110 | 0.06% |

The contrast matters for interpreting model quality. At 4,096 tokens, xLAM supplies 18.1% of rows and 1.6% of targets. Knowledge-agent keeps just 1.9% of its raw examples. The aggregate held-out score can therefore move while rare agentic capability is mostly unmeasured. The raw category labels cover instruction, constraints, conversation, reasoning, and tool calling, plus agentic in the 200K corpus. They do not establish a verified math/logical/coding breakdown.

### Integrity and limitations

- The original source datasets already contain different source proportions. The preparation shuffle is uniform over raw rows, followed by structural and length filtering. The trainer uses Transformers' random sampler over retained rows; micro-batch 1 and accumulation do not enforce a source quota at each optimizer step.
- The tokenizer keeps native IDs and promotes eight reserved slots. The Jinja generation span covers assistant reasoning, answers, tool calls, and assistant EOS. Dynamic padding sets padding labels to `-100`. Synthetic preflight checks mask and prefix behavior, and real-row auditing checks up to 20 eligible rows per source per split. It does not prove every tool trajectory is semantically valid. The main structural errors were rows ending on a non-assistant turn (218 and 241), protocol strings inside content (30 and 146), and empty assistant targets (5 and 19).
- Raw duplicate counts were 31 extra exact conversations in 50K train and 336 in 200K train. Exact matching used canonical message and tool JSON. Across train and validation there were 0 and 7 matching conversation keys, respectively. Case-folding and whitespace-normalizing only the first user prompt found 34 and 274 shared prompt keys, respectively. That broader test includes prompts with legitimately different context or responses.
- The same first-prompt normalization found zero exact training matches to the cached MATH-500, GSM8K test, and IFEval prompts for either corpus. This check does not detect paraphrases, later-turn matches, or contamination from pretraining. The audit also did not run Harbor or examine Terminal-Bench overlap.
- New preparation records source, category, raw ID, eligible and selected counts, input tokens, and supervised tokens. Set `deduplicate: true` to remove exact normalized conversation duplicates and prefer validation on train/validation collisions. This operates on normalized messages and tools, including their answers, and does not remove near-duplicates. It is opt-in so existing prepared profiles remain usable.
- `train_sampling: uniform_source` deterministically downsamples each source to roughly the same row count after filtering and shuffles the resulting rows. With the old retained counts, strict equal-source training would use only 10,073 examples from the 50K profile and 990 from the 200K profile. This is useful for controlled comparisons. Equal row counts can still produce unequal supervised token counts or trajectories per optimizer step.

## Training behavior

- SFT uses the prepared causal-LM labels directly. TRL 1.16's fused LM head projects supervised positions in tiles and normalizes by the number of supervised tokens in the accumulation window. The two local corpora have long and widely varying prompt/target lengths, making token-level versus example-level mix a material distinction.
- The 450M preset takes 10,000 optimizer steps at 8 examples per step and covered about 2.62 epochs in the saved run. The 275M preset uses 16 examples per step, a 25,000-step cosine schedule, and `stop_after: 10500`, approximately 1.04 passes over the measured retained data. The 810M preset takes 500 steps with a shorter context. The 1.4B and 2.7B presets use epoch mode at different contexts. These configs produce different data exposure and cannot isolate model size.
- SFT, GRPO, RLVR, and DPO now use FP16 AMP with loss scaling and FP32 trainable weights. This avoids performing optimizer updates directly on FP16 parameters. FP32 parameters, gradients, and two nominal byte-sized 8-bit Adam states alone cost roughly 7.54 GiB at 810M and 25.1 GiB at 2.7B, before activations and other allocator costs. The new 810M precision policy can require more VRAM than its previous BF16-storage recipe. Legacy BF16 checkpoints can warm-start a new run through `--init-from`.
- Cache is disabled for teacher-forced training and stays off with gradient checkpointing. There is no autoregressive decode loop during SFT or DPO. Benchmarked optimizations for training should focus on the FLA chunk kernel, full-attention SDPA/FlashAttention, sequence lengths, padding, checkpoint recomputation, and tokens per optimizer step. Set `training.gradient_checkpointing: false` for a controlled speed comparison when VRAM allows. Keep packing off until both the attention mask and the Gated DeltaNet recurrence reset at every example boundary.
- The example GRPO and RLVR runs use one prompt group and four responses per optimizer step on one GPU. If all responses in a group get the same reward, they produce no group-relative advantage. The CPU smoke demonstrated this with short, random responses. Use the logged reward spread, clipped/truncated fraction, and held-out verifier scores when sizing a real experiment. DPO uses sequence log-probability differences against a frozen reference, with another copy of the model resident during training.

## Why decoding was slow

OLMicro interleaves four Gated DeltaNet layers per full-attention layer. During prefill, the Gated DeltaNet chunk operation scans the prompt and the attention layers compute causal attention. During cached decoding, each new token advances the recurrent matrix and the Q/K/V short-convolution states. Only full-attention layers append K/V and attend to previous tokens. Ai2 reports a 12 KiB per-token 16-bit K/V footprint for 450M plus a fixed recurrent state. [OLMicro technical report](https://allenai.org/papers/olmicro)

Protocol v2 set `use_cache=False` in the model and every generate call. With prompt length \(P\) and \(T\) generated tokens, the full-attention layers then repeatedly process sequences growing from \(P\) to \(P+T-1\), with work proportional to the sum of their squared lengths. Cached decode changes that to one squared prefill plus attention against the existing sequence for each new token. The recurrent layers likewise stop rescanning the entire prefix per step. The HF cache is dynamic and concatenates attention K/V over time, so long cached decode still has memory traffic. vLLM adds paged attention and scheduling across requests.

The old 450M cache-off run saved 1,020 of 2,000 MATH-500 responses, 403,778 generated tokens, and 14,318 seconds of recorded runtime, about **28 tokens/s overall**. The old runner generated one response at a time, scored it, flushed its journal, and wrote progress before starting the next one. That rate includes pipeline overhead. A full default run allows up to 16.38M output tokens. Math is scored with `math_verify` on the final response after thinking; asking for a boxed answer does not force the parser to accept only boxes. The reported accuracy pools all four sampled responses per problem.

Protocol v3 defaults to FP16 and hybrid cache, preserves seeded sample ordering, and runs a short cached versus full prefix log-probability check before generation. Saved checkpoint source has the native cache class and the `get_query_offset()` hook needed by recent Transformers. Cache-off remains available for comparison. The cached 450M checkpoint passed log-probability parity on three CPU FP16 prompts with the PyTorch GDN fallback and matched a four-token greedy sample. This establishes the basic decode path on this checkpoint. CUDA/FLA parity, long-context stability, and throughput still need to be measured. The held-out evaluator projects only supervised positions through the LM head, with the teacher-forced cache off.

```bash
uv run python -m common.cache_probe runs/450m/final --tokens 128
uv run python -m common.cache_probe runs/450m/final --tokens 128 --attention flash_attention_2
```

The probe reports end-to-end tokens/s after warmup for each cache setting. Use the same checkpoint, prompt, token budget, and GPU when comparing. SDPA is the default full-attention path and can dispatch a fused CUDA kernel. The separate Gated DeltaNet fast path uses `flash-linear-attention==0.5.2` and is visible in the startup output as a `fla.ops` kernel. FlashAttention changes the full-attention layers while FLA changes the recurrent layers. For longer runs, report prefill latency, decode tokens/s, peak memory, and output quality separately. [Ai2 kernel and environment notes](https://github.com/allenai/olmicro/blob/7bb974d2687be22a6d3b8f43d82e1c66dab600b9/README.md)

## vLLM serving and rollouts

The pinned plugin registers `model_type=olmicro` and the `OlmicroForCausalLM` executor. The executor maps the HF projection names to fused vLLM weights, uses native full-attention and Gated DeltaNet layers, and declares the hybrid state shapes and dtypes. Both plugins must be installed from the same commit. Ai2's example uses BF16 by default and explicitly stores the recurrent SSM state in FP32 for parity. Use FP16 model math and keep that FP32 state. [Pinned vLLM plugin](https://github.com/allenai/olmicro/tree/7bb974d2687be22a6d3b8f43d82e1c66dab600b9/plugins/vllm_plugin) · [Pinned inference example](https://github.com/allenai/olmicro/blob/7bb974d2687be22a6d3b8f43d82e1c66dab600b9/scripts/inference/vllm_generate.py)

Install vLLM in its own environment. For online GRPO, TRL also imports vLLM's NCCL client, so use this environment for both commands and keep both processes on the same vLLM version. The serving wheel may require a newer NVIDIA driver than the repo's CUDA 12.8 wheel. The repo's ordinary `uv sync` environment stays available for HF-only runs.

```bash
REF=7bb974d2687be22a6d3b8f43d82e1c66dab600b9
VLLM_ENV="$HOME/.venvs/olmicro-vllm"
uv venv --python 3.12 "$VLLM_ENV"
uv pip install --python "$VLLM_ENV/bin/python" -r pyproject.toml 'vllm==0.25.1' \
  "olmicro-transformers-plugin @ git+https://github.com/allenai/olmicro.git@${REF}#subdirectory=plugins/transformers_plugin" \
  "olmicro-vllm-plugin @ git+https://github.com/allenai/olmicro.git@${REF}#subdirectory=plugins/vllm_plugin"
uv pip check --python "$VLLM_ENV/bin/python"
```

Serve the actual SFT checkpoint directory so the promoted token IDs, chat template, and `<|im_end|>` stop token match the policy. Run the command from the repo root.

```bash
CKPT="$PWD/runs/450m/final"
VLLM_USE_FLASHINFER_SAMPLER=0 "$VLLM_ENV/bin/vllm" serve "$CKPT" \
  --host 127.0.0.1 --port 8000 --served-model-name olmicro --model-impl vllm \
  --dtype float16 --mamba-ssm-cache-dtype float32 --max-model-len 4096
```

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"olmicro","messages":[{"role":"user","content":"What is 6 divided by 8?"}],"n":4,"max_tokens":96,"temperature":1.0}'
```

For **online** GRPO/RLVR, start the same server command on a second GPU with `CUDA_VISIBLE_DEVICES=1 VLLM_SERVER_DEV_MODE=1` and append `--weight-transfer-config '{"backend":"nccl"}' --logprobs-mode processed_logprobs --max-logprobs -1`. Use the same base checkpoint, leave the server on loopback, and start training on GPU 0.

```bash
CUDA_VISIBLE_DEVICES=0 "$VLLM_ENV/bin/python" -m rl.train rlvr \
  --checkpoint "$CKPT" --vllm-server http://127.0.0.1:8000 \
  --steps 2 --output runs/rlvr-vllm-smoke
```

TRL sends checkpoint-format parameters, refreshes the server after policy updates, invalidates its prefix cache, and obtains per-token sampling log-probabilities from the rollout engine. A normal OpenAI-compatible server is sufficient for fixed-checkpoint data generation. The weight-transfer endpoints and compatible CUDA/NCCL installations are required for synchronized online training. Verify the plugin registration logs, output/EOS parity against HF, and a weight-refresh rollout before relying on this path. Syncing full weights and running NCCL between GPUs can outweigh the gains for tiny rollout groups. Prefix reuse across requests depends on the hybrid runtime's supported prefix-cache mode and differs from per-request cached decode. [vLLM NCCL transfer](https://docs.vllm.ai/en/v0.25.0/training/weight_transfer/nccl/) · [vLLM cache controls](https://docs.vllm.ai/en/v0.25.1/configuration/engine_args/#cacheconfig)

For optional FP8 **inference**, test `--kv-cache-dtype fp8` to reduce attention-cache memory while keeping FP16 weights and FP32 recurrent state. An independent static-server experiment can try `--quantization fp8_per_tensor` on hardware with a compatible kernel. The plugin routes quantization settings to supported projections, but the resulting layer coverage, accuracy, speed, and plugin compatibility were not tested here. Compare each FP8 setting separately against FP16 before combining them. [vLLM online quantization](https://docs.vllm.ai/en/v0.25.1/features/quantization/online/) · [vLLM KV cache options](https://docs.vllm.ai/en/v0.25.0/api/vllm/config/cache/)
