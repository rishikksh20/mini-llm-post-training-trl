"""Check HF hybrid cache parity and measure FP16 decode on a local checkpoint."""
import argparse
from time import perf_counter

import torch

from . import ATTENTION_BACKENDS, gpu_check
from .model import load_checkpoint, report_backends


@torch.inference_mode()
def check_cache(model, ids):
    """Compare next-token distributions for two cached decode steps."""
    device = model.get_input_embeddings().weight.device
    tokens = torch.tensor([ids], device=device)
    if len(ids) < 3:
        raise ValueError('Cache check needs at least three tokens')
    try:
        prefill = model(input_ids=tokens[:, :-2], use_cache=True, logits_to_keep=1)
        cache = prefill.past_key_values
        for end in (len(ids) - 1, len(ids)):
            incremental = model(
                input_ids=tokens[:, end-1:end], attention_mask=torch.ones_like(tokens[:, :end]),
                past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = incremental.past_key_values
            if cache.get_seq_length() != end:
                raise ValueError('Cached KV length does not match the input')
            full = model(input_ids=tokens[:, :end], attention_mask=torch.ones_like(tokens[:, :end]),
                         use_cache=False, logits_to_keep=1)
            torch.testing.assert_close(
                incremental.logits.float().log_softmax(-1), full.logits.float().log_softmax(-1),
                rtol=0, atol=0.12)
    except (AttributeError, AssertionError, ValueError, RuntimeError) as exc:
        raise RuntimeError('Hybrid cache parity check failed. Inspect the model revision and attention '
                           'backend, or run the benchmark with --no-cache.') from exc


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('--prompt', default='Explain why the sky appears blue.')
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--attention', choices=ATTENTION_BACKENDS, default='sdpa')
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error('--tokens must be positive')
    gpu_check()
    tok = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = load_checkpoint(args.checkpoint, tok, torch.float16, args.attention).to('cuda').eval()
    report_backends(model)
    ids = tok.apply_chat_template(
        [{'role': 'user', 'content': args.prompt}], add_generation_prompt=True, return_dict=True)['input_ids']
    if len(ids) + args.tokens > model.config.max_position_embeddings:
        parser.error('Prompt plus output budget exceeds the model context')
    check_cache(model, ids)
    inputs = torch.tensor([ids], device='cuda')
    for use_cache in (False, True):
        generation = dict(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                          use_cache=use_cache, do_sample=False, pad_token_id=tok.pad_token_id)
        model.generate(**generation, max_new_tokens=4, min_new_tokens=4)
        torch.cuda.synchronize()
        start = perf_counter()
        model.generate(**generation, max_new_tokens=args.tokens, min_new_tokens=args.tokens)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        print(f'use_cache={use_cache} prompt={len(ids)} output={args.tokens} '
              f'latency={elapsed:.3f}s end_to_end={args.tokens / elapsed:.1f} tokens/s')


if __name__ == '__main__':
    main()
