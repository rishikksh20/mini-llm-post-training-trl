"""Pin dataset revisions, prepare assistant labels, and report the retained mix."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import random
import tempfile

from common import ROOT, digest, file_hash, versions, write_json
from common.config import PREPARE_KEYS, load_config, parser

from .formatting import assert_prefixes, encode_row, normalize_row, preflight
from .tokenizer import promote


def uniform_source_rows(groups, sources, limit, seed):
    """Downsample without replacement. Source counts differ by at most one."""
    missing = set(sources) - groups.keys()
    if missing:
        raise ValueError(f"No eligible rows for uniform sampling from: {', '.join(sorted(missing))}")
    if not groups:
        return []
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    capacity = min(map(len, groups.values())) * len(order)
    if limit is not None and not len(order) <= limit <= capacity:
        raise ValueError(f'uniform_source train_limit must be between {len(order)} and {capacity}')
    quota, extra = divmod(capacity if limit is None else limit, len(order))
    selected = []
    for index, source in enumerate(order):
        selected.extend(groups[source][:quota + (index < extra)])
    rng.shuffle(selected)
    return selected


def conversation_key(row):
    # Ignore provenance metadata and normalize serialized tools and inline reasoning.
    messages, tools = normalize_row(row)
    keys = ('role', 'content', 'reasoning_content', 'tool_calls', 'name')
    return digest([{key: m[key] for key in keys if key in m} for m in messages] + [tools])


def validation_keys(raw):
    keys = set()
    for row in raw:
        try:
            keys.add(conversation_key(row))
        except (ValueError, TypeError, KeyError):
            continue
    return keys


def prepare_split(raw, split, c, tok, rejected, heldout_keys):
    from tqdm import tqdm

    rows, groups = [], defaultdict(list)
    totals, audited = Counter(), Counter()
    by_source, by_category = defaultdict(Counter), defaultdict(Counter)
    cap = c['train_limit' if split == 'train' else 'eval_limit']
    uniform = split == 'train' and c['train_sampling'] == 'uniform_source'
    seen = set()
    raw_order = raw.shuffle(seed=c['seed'], load_from_cache_file=False, keep_in_memory=True)
    for row in tqdm(raw_order, desc=split):
        source, category = row.get('source') or 'unknown', row.get('category') or 'unknown'
        counts = (totals, by_source[source], by_category[category])
        for count in counts:
            count['scanned'] += 1
        reason = None
        if row.get('tool_resolution') == 'ambiguous':
            reason = 'ambiguous_tool'
        else:
            try:
                encoded = encode_row(row, tok)
                if len(encoded['input_ids']) > c['max_length']:
                    reason = 'overlength'
                else:
                    if c['deduplicate']:
                        key = conversation_key(row)
                        if split == 'train' and key in heldout_keys:
                            reason = 'validation_overlap'
                        elif key in seen:
                            reason = 'duplicate'
                        else:
                            seen.add(key)
                    if reason is None and audited[source] < 20:
                        assert_prefixes(row, tok)
                        audited[source] += 1
            except (ValueError, KeyError, TypeError) as exc:
                if 'assistant mask' in str(exc) or 'assistant EOS count' in str(exc):
                    raise
                reason = 'structural_error: ' + str(exc)[:180]
        if reason:
            for count in counts:
                count[reason.split(':', 1)[0]] += 1
            rejected.write(json.dumps({'split': split, 'id': row.get('id'), 'source': source,
                                       'category': category, 'reason': reason}) + '\n')
            continue
        for count in counts:
            count['eligible'] += 1
        encoded.update(id=row.get('id'), source=source, category=category)
        if uniform:
            groups[source].append(encoded)
        elif cap is None or len(rows) < cap:
            rows.append(encoded)

    if uniform:
        rows = uniform_source_rows(groups, by_source, cap, c['seed'])
    if not rows:
        raise RuntimeError(f'No accepted rows in {split}')
    for row in rows:
        for count in (totals, by_source[row['source']], by_category[row['category']]):
            count['accepted'] += 1
            count['tokens'] += len(row['input_ids'])
            count['supervised_tokens'] += sum(label != -100 for label in row['labels'])
    return rows, {**totals, 'by_source': by_source, 'by_category': by_category}


def main():
    from datasets import Dataset, DatasetDict, load_dataset
    from huggingface_hub import HfApi

    args = parser(__doc__).parse_args()
    c = load_config(args.config)
    out = Path(c['prepared_dir'])
    if out.exists():
        raise SystemExit(f'{out} exists; reuse it or choose a fresh prepared_dir')
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.prepare-', dir=out.parent))
    try:
        api = HfApi()
        model_sha = api.model_info(c['model'], revision=c['model_revision']).sha
        dataset_sha = api.dataset_info(c['dataset'], revision=c['dataset_revision']).sha
        template = ROOT / 'templates/chat_template.jinja'
        tok, _ = promote(c['model'], model_sha, work / 'tokenizer', template.read_text())
        preflight(tok)
        raw = load_dataset(c['dataset'], revision=dataset_sha)
        heldout_keys = validation_keys(raw['validation']) if c['deduplicate'] else set()
        results, stats = {}, {}
        with (work / 'rejected.jsonl').open('w') as rejected:
            for split in ('train', 'validation'):
                rows, stats[split] = prepare_split(raw[split], split, c, tok, rejected, heldout_keys)
                results[split] = Dataset.from_list(rows)
        DatasetDict(results).save_to_disk(str(work / 'dataset'))
        write_json(work / 'statistics.json', stats)
        hashes = {str(p.relative_to(work)): file_hash(p)
                  for folder in ('dataset', 'tokenizer') for p in sorted((work / folder).rglob('*'))
                  if p.is_file()}
        write_json(work / 'manifest.json', {
            'config': {k: c[k] for k in PREPARE_KEYS},
            'model_sha': model_sha, 'dataset_sha': dataset_sha, 'template_hash': file_hash(template),
            'tokenizer_hash': hashes['tokenizer/tokenizer.json'], 'artifact_hashes': hashes,
            'versions': versions(),
        })
        work.rename(out)
        print(json.dumps(stats, indent=2))
        print('Prepared:', out)
    except Exception:
        print('Preparation failed; diagnostic scratch retained:', work)
        raise


if __name__ == '__main__':
    main()
