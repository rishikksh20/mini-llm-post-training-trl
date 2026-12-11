"""Load original base + initialize promoted rows, or reload trained checkpoint."""
from . import read_json

def load_base(c, prep, manifest, tok):
    import torch
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(
        c['model'], revision=manifest['model_sha'], trust_remote_code=True,
        dtype=torch.float32, attn_implementation=c.get('attn_implementation', 'sdpa'))
    records=read_json(prep/'tokenizer/promotion_records.json')
    a,b=model.get_input_embeddings().weight,model.get_output_embeddings().weight
    assert a.shape[0]==b.shape[0]==model.config.vocab_size
    assert max(tok.get_vocab().values())<a.shape[0]
    with torch.no_grad():
        for w in [a] if a.data_ptr()==b.data_ptr() else [a,b]:
            updates={r['token_id']:w[r['source_ids']].float().mean(dim=0).clone() for r in records}
            for i,v in updates.items(): w[i].copy_(v.to(w.dtype))
    assert all(p.requires_grad for p in model.parameters())
    sync(model,tok)
    return model

def sync(model,tok):
    for obj in (model.config,model.generation_config):
        obj.use_cache=False
        for key in ('bos_token_id','eos_token_id','pad_token_id'):
            setattr(obj,key,getattr(tok,key))


def load_checkpoint(path, tok, dtype, attention='sdpa'):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    saved = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if saved.get_vocab() != tok.get_vocab() or saved.chat_template != tok.chat_template:
        raise ValueError('Checkpoint vocabulary or template differs from the prepared tokenizer')
    for key in ('bos_token_id', 'eos_token_id', 'pad_token_id'):
        if getattr(saved, key) != getattr(tok, key):
            raise ValueError(f'Checkpoint {key} differs from the prepared tokenizer')
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, dtype=dtype, attn_implementation=attention)
    sync(model, tok)
    return model


def report_backends(model):
    linear = next((module for module in model.modules() if hasattr(module, 'chunk_gated_delta_rule')), None)
    gdn = getattr(linear.chunk_gated_delta_rule, '__module__', 'unknown') if linear is not None else 'unknown'
    print(f'Attention backend: {model.config._attn_implementation}; Gated DeltaNet chunk kernel: {gdn}', flush=True)
