"""Runtime and file helpers shared by the training packages."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATTENTION_BACKENDS = ('sdpa', 'flash_attention_2', 'flash_attention_3', 'flash_attention_4', 'eager')

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + '\n')

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def file_hash(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

def gpu_check():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('This FP16 recipe requires a CUDA GPU.')
    if torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError('Ampere or newer GPU required by this recipe.')
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(),
          round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), 'GiB')

def versions():
    from importlib.metadata import version, PackageNotFoundError
    result = {}
    for name in ('torch', 'transformers', 'trl', 'datasets', 'accelerate', 'bitsandbytes', 'tokenizers',
                 'flash-linear-attention', 'lm-eval', 'math-verify', 'tensorboard', 'nltk', 'langdetect',
                 'immutabledict', 'vllm', 'olmicro-vllm-plugin', 'olmicro-transformers-plugin'):
        try: result[name] = version(name)
        except PackageNotFoundError: pass
    return result
