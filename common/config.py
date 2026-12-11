"""Load model presets and verify prepared dataset manifests."""
import argparse
import os
from pathlib import Path

import yaml

from . import ATTENTION_BACKENDS, ROOT, file_hash, read_json, versions

PREPARE_KEYS = ('model', 'dataset', 'max_length', 'seed', 'model_revision',
                'dataset_revision', 'train_limit', 'eval_limit', 'train_sampling', 'deduplicate')
PREPARE_DEFAULTS = {'train_sampling': 'proportional', 'deduplicate': False}


def load_config(path):
    c = yaml.safe_load(Path(path).read_text())
    if not isinstance(c, dict):
        raise ValueError('Expected a YAML mapping')
    c['dataset'] = os.environ.get('SFT_DATASET', c.get('dataset'))
    for key, default in PREPARE_DEFAULTS.items():
        c.setdefault(key, default)
    c.setdefault('attn_implementation', 'sdpa')
    for key in ('model', 'dataset', 'model_revision', 'dataset_revision', 'prepared_dir', 'output_dir'):
        if not isinstance(c.get(key), str) or not c[key].strip():
            raise ValueError(f'{key} must be a nonempty string')
    if 'YOUR_USERNAME' in c['dataset']:
        raise ValueError('Set SFT_DATASET or edit dataset in YAML')
    if type(c.get('seed')) is not int or not 0 <= c['seed'] < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if type(c.get('max_length')) is not int or c['max_length'] < 2:
        raise ValueError('max_length must be an integer of at least 2')
    for key in ('train_limit', 'eval_limit'):
        if c.setdefault(key, None) is not None and (type(c[key]) is not int or c[key] < 1):
            raise ValueError(f'{key} must be null or a positive integer')
    if c['train_sampling'] not in ('proportional', 'uniform_source'):
        raise ValueError('train_sampling must be proportional or uniform_source')
    if type(c['deduplicate']) is not bool:
        raise ValueError('deduplicate must be a boolean')
    if c['attn_implementation'] not in ATTENTION_BACKENDS:
        raise ValueError(f'Unsupported attn_implementation: {c["attn_implementation"]}')
    return c

def parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument('--config', required=True)
    return p


def prepared_manifest(c):
    p = Path(c['prepared_dir'])
    m = read_json(p / 'manifest.json')
    for key in PREPARE_KEYS:
        default = PREPARE_DEFAULTS.get(key)
        if m['config'].get(key, default) != c.get(key, default):
            raise ValueError(f'Prepared data mismatch: {key}; use a new prepared_dir and rerun prepare')
    if m['template_hash'] != file_hash(ROOT / 'templates/chat_template.jinja'):
        raise ValueError('Template changed; prepare again in a new directory')
    if m['tokenizer_hash'] != file_hash(p / 'tokenizer/tokenizer.json'):
        raise ValueError('Prepared tokenizer changed')
    for name, expected in m.get('artifact_hashes', {}).items():
        if file_hash(p / name) != expected:
            raise ValueError(f'Prepared artifact changed: {name}')
    installed = versions()
    for name in ('transformers','tokenizers','datasets'):
        if m['versions'].get(name) != installed.get(name):
            raise ValueError(f'{name} version changed since preparation; reprepare')
    return p, m
