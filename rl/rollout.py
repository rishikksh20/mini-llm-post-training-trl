"""Configure local Hugging Face or synchronized vLLM rollouts for GRPO and RLVR."""
from common.tokenizer import unassigned_token_ids


def rollout_options(tok, vocab_size, *, use_cache, server_url):
    excluded_tokens = sorted(unassigned_token_ids(tok, vocab_size) | {tok.pad_token_id})
    if server_url:
        # vLLM clips logit bias scores at -100.
        generation = {'logit_bias': {str(token_id): -100 for token_id in excluded_tokens}}
    else:
        generation = {'use_cache': use_cache, 'suppress_tokens': excluded_tokens}

    return {
        'generation_kwargs': generation,
        'use_vllm': bool(server_url),
        'vllm_mode': 'server',
        'vllm_server_base_url': server_url,
    }
