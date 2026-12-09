import argparse
import hashlib
import json
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + '\n')

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_config(path):
    c = yaml.safe_load(Path(path).read_text())
    c['dataset'] = os.environ.get('SFT_DATASET', c['dataset'])
    if 'YOUR_USERNAME' in c['dataset']:
        raise ValueError('Set SFT_DATASET or edit dataset in YAML')
    return c

def parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument('--config', required=True)
    return p

def gpu_check():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This recipe requires a CUDA GPU with native BF16 support (Ampere or newer).')
    if torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError('Ampere or newer GPU required by this recipe.')
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(),
          round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), 'GiB')

def versions():
    from importlib.metadata import version, PackageNotFoundError
    result = {}
    for name in ('torch','transformers','trl','datasets','accelerate','bitsandbytes','tokenizers','flash-linear-attention','lm-eval','math-verify','tensorboard','nltk','langdetect','immutabledict'):
        try: result[name] = version(name)
        except PackageNotFoundError: pass
    return result

def prepared_manifest(c):
    p = Path(c['prepared_dir'])
    m = read_json(p / 'manifest.json')
    for key in ('model','dataset','max_length','seed','model_revision','dataset_revision','train_limit','eval_limit'):
        if m['config'][key] != c[key]:
            raise ValueError(f'Prepared data mismatch: {key}; use a new prepared_dir and rerun prepare')
    if m['template_hash'] != file_hash(ROOT / 'templates/chat_template.jinja'):
        raise ValueError('Template changed; prepare again in a new directory')
    if m['tokenizer_hash'] != file_hash(p / 'tokenizer/tokenizer.json'):
        raise ValueError('Prepared tokenizer changed')
    for name in ('transformers','tokenizers','datasets'):
        if m['versions'].get(name) != versions().get(name):
            raise ValueError(f'{name} version changed since preparation; reprepare')
    return p, m
