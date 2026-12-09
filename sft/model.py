"""Load original base + initialize promoted rows, or reload trained checkpoint."""
from .common import read_json

def load_base(c, prep, manifest, tok):
    import torch
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(c['model'],revision=manifest['model_sha'],trust_remote_code=True,dtype=torch.float32)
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


def cast_training_weights(model, dtype):
    # Model implementations can nominate numerically sensitive modules to keep FP32.
    import torch
    if dtype=='float32': return model
    if dtype!='bfloat16': raise ValueError('Unsupported storage dtype')
    keep=tuple((getattr(model,'_keep_in_fp32_modules',None) or []) + (getattr(model,'_keep_in_fp32_modules_strict',None) or []))
    with torch.no_grad():
        for name,p in model.named_parameters():
            if p.is_floating_point() and not any(k in name.split('.') for k in keep):
                p.data=p.data.to(torch.bfloat16)
    return model
