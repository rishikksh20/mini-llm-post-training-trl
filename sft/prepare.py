"""Pin revisions, pull raw 50K, promote tokenizer, format and save labels."""
from collections import Counter, defaultdict
from pathlib import Path
import json, shutil, tempfile
from .common import ROOT, parser, load_config, write_json, file_hash, versions
from .tokenizer import promote
from .formatting import encode_row, assert_prefixes, preflight

def main():
    from datasets import load_dataset, Dataset, DatasetDict
    from huggingface_hub import HfApi
    from tqdm import tqdm
    a = parser(__doc__).parse_args(); c = load_config(a.config)
    out = Path(c['prepared_dir'])
    if out.exists(): raise SystemExit(f'{out} exists; reuse it or choose a fresh prepared_dir')
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.prepare-', dir=out.parent))
    try:
        api = HfApi()
        model_sha = api.model_info(c['model'], revision=c['model_revision']).sha
        dataset_sha = api.dataset_info(c['dataset'], revision=c['dataset_revision']).sha
        template = ROOT / 'templates/chat_template.jinja'
        tok, records = promote(c['model'], model_sha, work/'tokenizer', template.read_text())
        preflight(tok)
        raw = load_dataset(c['dataset'], revision=dataset_sha)
        results, stats = {}, {}
        with (work/'rejected.jsonl').open('w') as rejected:
            for split in ('train','validation'):
                rows=[]; counts=Counter(); by=defaultdict(Counter); audited=Counter()
                cap = c['train_limit'] if split=='train' else c['eval_limit']
                for row in tqdm(raw[split].shuffle(seed=c['seed']), desc=split):
                    source=row.get('source','unknown'); counts['scanned']+=1; by[source]['scanned']+=1
                    reason=None
                    if row.get('tool_resolution')=='ambiguous': reason='ambiguous_tool'
                    else:
                        try:
                            e=encode_row(row,tok)
                            if len(e['input_ids'])>c['max_length']: reason='overlength'
                            elif audited[source]<20:
                                assert_prefixes(row,tok); audited[source]+=1
                        except (ValueError, KeyError, TypeError) as exc:
                            # Structural issues are recorded, but mask/EOS failures are fatal.
                            if 'assistant mask' in str(exc) or 'assistant EOS count' in str(exc): raise
                            reason='structural_error: '+str(exc)[:180]
                    if reason:
                        key=reason.split(':',1)[0]; counts[key]+=1; by[source][key]+=1
                        rejected.write(json.dumps({'split':split,'id':row.get('id'),'source':source,'reason':reason})+'\n')
                        continue
                    rows.append(e); counts['accepted']+=1; by[source]['accepted']+=1
                    counts['tokens']+=len(e['input_ids']); counts['supervised_tokens']+=sum(x!=-100 for x in e['labels'])
                    if cap is not None and len(rows)>=cap: break
                if not rows: raise RuntimeError(f'No accepted rows in {split}')
                results[split]=Dataset.from_list(rows)
                stats[split]={**counts,'by_source':{k:dict(v) for k,v in by.items()}}
        DatasetDict(results).save_to_disk(str(work/'dataset'))
        write_json(work/'statistics.json',stats)
        write_json(work/'manifest.json', {'config':{k:c[k] for k in ('model','dataset','max_length','seed','model_revision','dataset_revision','train_limit','eval_limit')},'model_sha':model_sha,'dataset_sha':dataset_sha,'template_hash':file_hash(template),'tokenizer_hash':file_hash(work/'tokenizer/tokenizer.json'),'versions':versions()})
        work.rename(out)
        print(json.dumps(stats,indent=2)); print('Prepared:',out)
    except Exception:
        print('Preparation failed; diagnostic scratch retained:',work)
        raise

if __name__=='__main__': main()
