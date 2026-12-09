"""Same protocol, frozen examples, greedy cache-off generation before and after SFT."""
import json, math, time
from pathlib import Path
from collections import defaultdict
from .common import parser, load_config, prepared_manifest, gpu_check, write_json, read_json, digest, versions, file_hash
from .bench_cases import make_cases, score
from .model import load_base, sync

SUITES=('instruct','format','tools','ifeval','math500','gsm8k')

def parse_completion(text, thinking):
    # Prompt already contains the opening tag (or the full empty think block).
    if thinking:
        if text.count('</think>')!=1 or '<think>' in text: return '',False
        return text.split('</think>',1)[1].strip(),True
    return text.strip(), not ('<think>' in text or '</think>' in text)

def freeze_cases(c):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    b=c['benchmark']; api=HfApi(); result={}; revisions={}
    for suite in b['suites']:
        limit=b['limit']
        if suite in ('ifeval','math500','gsm8k'):
            repo,subset,split={'ifeval':('google/IFEval',None,'train'),'math500':('HuggingFaceH4/MATH-500',None,'test'),'gsm8k':('openai/gsm8k','main','test')}[suite]
            sha=api.dataset_info(repo).sha; revisions[suite]=sha
            ds=load_dataset(repo,subset,split=split,revision=sha)
            # Fixed original order; quick subsets are NOT full official scores.
            if limit is not None: ds=ds.select(range(min(limit,len(ds))))
            rows=[]
            for row in ds:
                if suite=='ifeval': rows.append({'prompt':row['prompt'],'doc':row})
                elif suite=='math500': rows.append({'prompt':row['problem']+'\nGive the final answer in \\boxed{}.', 'expected':row['answer']})
                else: rows.append({'prompt':row['question']+'\nGive the final numeric answer in \\boxed{}.', 'expected':row['answer'].split('####')[-1].strip()})
        else:
            rows=make_cases(suite)
            if limit is not None: rows=rows[:limit]
        result[suite]=rows
    return {'cases':result,'revisions':revisions}

def summarize(items):
    # Flatten instruction-level results across instructions, not per-prompt means.
    values=defaultdict(list)
    for x in items:
        for k,v in x.items(): values[k].extend(v if isinstance(v,list) else [v])
    return {'n':len(items),**{k:sum(v)/len(v) for k,v in values.items() if v}}

def evaluate_case(suite, case, final, valid_mode):
    if suite=='ifeval':
        from lm_eval.tasks.ifeval.utils import process_results
        return process_results(case['doc'],[final if valid_mode else ''])
    if suite in ('math500','gsm8k'):
        from math_verify import parse, verify
        gold=parse(r'\boxed{'+case['expected'].replace(',','')+'}' if suite=='gsm8k' else r'\boxed{'+case['expected']+'}')
        pred=parse(final) if valid_mode else []
        return {'correct':bool(gold and pred and verify(gold,pred)), 'parsed':bool(pred)}
    result=score(case,final if valid_mode else '')
    # Keep denominator consistent when an output is invalid.
    if suite=='format' or (suite=='tools' and case['kind']=='tool'): result.setdefault('valid',False)
    return result

def main():
    import torch
    from datasets import load_from_disk
    from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
    from tqdm import tqdm
    p=parser(__doc__); p.add_argument('--stage',required=True,choices=['pre','post']); p.add_argument('--checkpoint'); p.add_argument('--out'); a=p.parse_args()
    c=load_config(a.config); prep,m=prepared_manifest(c); b=c['benchmark']; gpu_check(); set_seed(c['seed'])
    root=Path(a.out or c['output_dir']+'-benchmark'); root.mkdir(parents=True,exist_ok=True)
    frozen=root/'frozen.json'; tok=AutoTokenizer.from_pretrained(prep/'tokenizer',trust_remote_code=True)
    contract={'prepared_manifest':m,'benchmark':b,'versions':versions(),'dtype':'bfloat16','use_cache':False,'do_sample':False,'template_hash':m['template_hash']}
    if a.stage=='pre':
        if frozen.exists():
            manifest=read_json(frozen)
            if manifest['contract']!=contract: raise ValueError('Frozen benchmark differs; choose another --out')
        else:
            manifest={'contract':contract,**freeze_cases(c)}
            write_json(frozen,manifest)
    else:
        manifest=read_json(frozen)
        if manifest['contract']!=contract: raise ValueError('Benchmark configuration/preparation/packages changed; use same configuration and environment')
    out=root/a.stage
    if out.exists(): raise ValueError(f'{out} exists; move it before rerunning')
    out.mkdir()
    if a.stage=='pre':
        if a.checkpoint: raise ValueError('Pre evaluation always uses the initialized original base')
        model=load_base(c,prep,m,tok); checkpoint=c['model']+'@'+m['model_sha']+' (promoted, before SFT)'
    else:
        ck=Path(a.checkpoint or c['output_dir']+'/final')
        # Intermediate checkpoints are supported if their parent has matching run provenance.
        provenance=read_json(ck/'sft_provenance.json') if (ck/'sft_provenance.json').exists() else read_json(ck.parent/'run_config.json')
        if provenance['prepared_manifest']!=m: raise ValueError('Checkpoint belongs to a different prepared dataset')
        saved_tok=AutoTokenizer.from_pretrained(ck,trust_remote_code=True)
        if saved_tok.get_vocab()!=tok.get_vocab() or saved_tok.chat_template!=tok.chat_template: raise ValueError('Checkpoint tokenizer or template differs')
        for key in ('bos_token_id','eos_token_id','pad_token_id'):
            if getattr(saved_tok,key)!=getattr(tok,key): raise ValueError('Checkpoint control token differs')
        for tag in ('<think>','</think>','<tool_call>','</tool_call>','<tool_response>','</tool_response>','<tools>','</tools>'):
            if saved_tok.encode(tag,add_special_tokens=False)!=tok.encode(tag,add_special_tokens=False): raise ValueError('Checkpoint atomic tokens differ')
        model=AutoModelForCausalLM.from_pretrained(ck,trust_remote_code=True,dtype=torch.bfloat16); checkpoint=str(ck)
    sync(model,tok); model.to(device='cuda',dtype=torch.bfloat16).eval()
    # Suppress unassigned padded vocabulary IDs equally for all runs.
    assigned=set(tok.get_vocab().values()); suppressed=sorted(set(range(model.config.vocab_size))-assigned)
    @torch.inference_mode()
    def generate(case,suite):
        thinking=suite in b['thinking_suites']; budget=b['max_new_tokens'][suite]
        enc=tok.apply_chat_template([{'role':'user','content':case['prompt']}],tools=case.get('tools') or None,
            enable_thinking=thinking,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt')
        inputs={k:v.to('cuda') for k,v in enc.items() if k in ('input_ids','attention_mask')}
        n=inputs['input_ids'].shape[1]
        if n+budget>b['max_context']: raise ValueError(f'Benchmark context exceeds configured cap: {n}+{budget}; increase max_context in both runs')
        y=model.generate(**inputs,do_sample=False,use_cache=False,max_new_tokens=budget,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,suppress_tokens=suppressed or None)[0,n:].tolist()
        eos=bool(y and y[-1]==tok.eos_token_id); raw=tok.decode(y[:-1] if eos else y,skip_special_tokens=False)
        final,mode_ok=parse_completion(raw,thinking)
        return raw,final,mode_ok,eos,len(y)
    results={}; start=time.monotonic()
    for suite,cases in manifest['cases'].items():
        rows=[]
        with (out/f'{suite}.jsonl').open('w') as f:
            for case in tqdm(cases,desc=suite):
                raw,final,mode_ok,eos,n=generate(case,suite)
                metrics=evaluate_case(suite,case,final,mode_ok)
                metrics.update({'thinking_syntax_ok':mode_ok,'eos':eos,'generated_tokens':n})
                rows.append(metrics)
                f.write(json.dumps({'case':case,'raw':raw,'final':final,'scores':metrics},ensure_ascii=False)+'\n'); f.flush()
        results[suite]=summarize(rows); print(suite,results[suite])
    # Identical teacher-forced validation rows and explicit shift/mask for both stages.
    ds=load_from_disk(str(prep/'dataset'))['validation']; loss_sum=correct=count=0
    with torch.inference_mode():
        for row in tqdm(ds,desc='Held-out NLL'):
            ids=torch.tensor([row['input_ids']],device='cuda'); labels=torch.tensor(row['labels'][1:],device='cuda'); mask=labels!=-100
            logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,:-1][mask].float()
            targets=labels[mask]; loss_sum+=torch.nn.functional.cross_entropy(logits,targets,reduction='sum').item()
            correct+=(logits.argmax(-1)==targets).sum().item(); count+=targets.numel()
    results['heldout']={'n':len(ds),'supervised_tokens':count,'nll':loss_sum/count,'perplexity':math.exp(min(loss_sum/count,700)),'token_accuracy':correct/count}
    write_json(out/'results.json',{'checkpoint':checkpoint,'frozen_hash':digest(manifest),'contract':contract,'results':results,'runtime_seconds':time.monotonic()-start})
    print(results['heldout']); print('Saved',out/'results.json')
if __name__=='__main__': main()
