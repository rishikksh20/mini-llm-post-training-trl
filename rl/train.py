"""Train a local OLMicro SFT checkpoint with GRPO, RLVR, or DPO."""
import argparse
from pathlib import Path

from common import ATTENTION_BACKENDS, file_hash, gpu_check, read_json, versions, write_json
from common.model import load_checkpoint, report_backends

from .formatting import EXAMPLE_DATA, load_examples
from .rewards import make_reward
from .rollout import rollout_options


def main():
    import torch
    from transformers import AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('grpo', 'rlvr', 'dpo'))
    parser.add_argument('--checkpoint', required=True, help='Local SFT checkpoint with the promoted tokenizer')
    parser.add_argument('--data', type=Path, default=EXAMPLE_DATA)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--context', type=int, default=512)
    parser.add_argument('--max-completion', type=int, default=96)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--attention', choices=ATTENTION_BACKENDS, default='sdpa')
    parser.add_argument('--no-cache', action='store_true', help='Disable the cache for local HF rollouts')
    parser.add_argument('--vllm-server', help='TRL-compatible vLLM server on a separate GPU')
    args = parser.parse_args()
    if args.steps < 1 or args.context < 2 or args.max_completion < 1 or args.group_size < 2:
        parser.error('Use positive steps/completion size and context/group size of at least two')
    if args.vllm_server and (args.method == 'dpo' or args.no_cache):
        parser.error('--vllm-server applies only to GRPO/RLVR and requires cached rollouts')
    if not Path(args.checkpoint).is_dir():
        parser.error('--checkpoint must point to a local checkpoint directory')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('--output must be an empty or new directory')

    tok = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    if tok.eos_token != '<|im_end|>' or tok.convert_tokens_to_ids('</think>') in (None, tok.unk_token_id):
        parser.error('Expected the promoted OLMicro tokenizer from SFT')
    data = load_examples(args.data, args.method, tok, args.context, args.max_completion)
    gpu_check()
    set_seed(args.seed)
    model = load_checkpoint(args.checkpoint, tok, torch.float32, args.attention)
    if args.context > model.config.max_position_embeddings:
        parser.error('--context exceeds the model context')
    report_backends(model)
    training_options = dict(
        output_dir=str(args.output), max_steps=args.steps, learning_rate=5e-6,
        per_device_train_batch_size=1, fp16=True, bf16=False, tf32=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        optim='adamw_bnb_8bit', save_strategy='no', logging_steps=1, report_to='none',
        seed=args.seed, data_seed=args.seed,
    )
    if args.method == 'dpo':
        config = DPOConfig(max_length=args.context, beta=0.1, **training_options)
        reference = load_checkpoint(args.checkpoint, tok, torch.float16, args.attention)
        reference.requires_grad_(False).eval()
        trainer = DPOTrainer(model=model, ref_model=reference, args=config, train_dataset=data, processing_class=tok)
    else:
        rollout = rollout_options(
            tok, model.config.vocab_size, use_cache=not args.no_cache, server_url=args.vllm_server)
        config = GRPOConfig(
            loss_type='grpo', beta=0.0, num_generations=args.group_size,
            gradient_accumulation_steps=args.group_size, max_completion_length=args.max_completion,
            temperature=1.0, top_p=1.0, top_k=0, disable_dropout=True,
            **rollout, **training_options,
        )
        trainer = GRPOTrainer(
            model=model, args=config, train_dataset=data, processing_class=tok,
            reward_funcs=make_reward(verifiable_only=args.method == 'rlvr'),
        )
    trainer.train()
    trainer.save_model(str(args.output / 'final'))
    tok.save_pretrained(args.output / 'final')
    checkpoint = Path(args.checkpoint)
    run = {'arguments': vars(args), 'data_sha256': file_hash(args.data), 'versions': versions(), 'precision': 'fp16'}
    for path in (checkpoint / 'posttrain_provenance.json', checkpoint / 'sft_provenance.json',
                 checkpoint.parent / 'run_config.json'):
        if path.is_file():
            previous = read_json(path)
            if 'prepared_manifest' in previous:
                run['prepared_manifest'] = previous['prepared_manifest']
                break
    write_json(args.output / 'final/posttrain_provenance.json', run)


if __name__ == '__main__':
    main()
