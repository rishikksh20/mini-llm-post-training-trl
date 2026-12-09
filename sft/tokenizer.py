"""Native BPE reserved-slot promotion. No vocabulary expansion."""
import json, re, hashlib
from pathlib import Path
from .common import read_json, write_json

RESERVED_MAPPING = dict(zip(
    [f"<|extra_id_{i}|>" for i in range(1,9)],
    ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<tools>", "</tools>"]))

def promote(MODEL_ID, model_sha, output, TEMPLATE):
    from transformers import AutoTokenizer
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    token = None  # use HF_TOKEN or cached hf auth login
    original = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_sha, trust_remote_code=True, token=token)
    assert original.is_fast, "A fast tokenizer is required for assistant masks."
    original_vocab = original.get_vocab()
    raw_path = hf_hub_download(MODEL_ID, "tokenizer.json", revision=model_sha, token=token)
    raw_json = read_json(raw_path)
    raw_backend = Tokenizer.from_file(raw_path)
    assert raw_backend.get_vocab(with_added_tokens=True) == original_vocab, "HF wrapper differs from raw tokenizer; inspect before proceeding."
    assert raw_json["model"]["type"] == "BPE"
    # Print actual reserved IDs, not assumed IDs.
    reserved = {k:v for k,v in original_vocab.items() if re.fullmatch(r"<\|extra_id_\d+\|>", k)}
    print("Original reserved IDs:", sorted(reserved.items(), key=lambda kv: kv[1]))
    assert set(RESERVED_MAPPING) <= set(reserved), "Requested reserved slots are absent."
    print("Reserved slots remaining:", sorted(set(reserved) - set(RESERVED_MAPPING)))
    # Fresh scratch directory: never edit downloaded HF cache or previous tokenizer.
    TOKENIZER_DIR = Path(output)
    assert not TOKENIZER_DIR.exists(), "Use a fresh tokenizer output directory"
    TOKENIZER_DIR.mkdir(parents=True)
    original.save_pretrained(TOKENIZER_DIR)
    # Use original tokenizer.json to retain exact pre-tokenizer, merges and normalizer.
    data = read_json(raw_path)
    vocab = data["model"]["vocab"]
    added = {item["id"]: item for item in data["added_tokens"]}
    config_path = TOKENIZER_DIR / "tokenizer_config.json"
    config = read_json(config_path)
    decoder = config.setdefault("added_tokens_decoder", {})
    promotion_records = []

    for old_token, new_token in RESERVED_MAPPING.items():
        assert new_token not in original_vocab, f"Target already exists: {new_token}"
        slot = reserved[old_token]
        source_ids = raw_backend.encode(new_token, add_special_tokens=False).ids
        assert source_ids and slot not in source_ids
        # Reserved slots must not be BPE merge operands/results.
        for merge in data["model"]["merges"]:
            parts = merge.split(" ") if isinstance(merge, str) else merge
            assert old_token not in parts and "".join(parts) != old_token
        if old_token in vocab:
            assert vocab.pop(old_token) == slot
            vocab[new_token] = slot
        else:
            assert added[slot]["content"] == old_token, "Unexpected added-only slot"
        metadata = dict(content=new_token, single_word=False, lstrip=False,
                        rstrip=False, normalized=False, special=False)
        added[slot] = dict(id=slot, **metadata)
        decoder[str(slot)] = metadata.copy()
        promotion_records.append(dict(old_token=old_token, new_token=new_token,
                                      token_id=slot, source_ids=source_ids))

    data["added_tokens"] = sorted(added.values(), key=lambda x: x["id"])
    write_json(TOKENIZER_DIR / "tokenizer.json", data)

    def retired(value):
        return (value in RESERVED_MAPPING if isinstance(value, str) else
                value.get("content") in RESERVED_MAPPING if isinstance(value, dict) else False)

    def clean_metadata(obj):
        for key in ("additional_special_tokens", "extra_special_tokens", "special_tokens"):
            value = obj.get(key)
            if isinstance(value, list): obj[key] = [x for x in value if not retired(x)]
            elif isinstance(value, dict): obj[key] = {k:v for k,v in value.items() if not retired(v)}
        return obj

    write_json(config_path, clean_metadata(config))
    path = TOKENIZER_DIR / "special_tokens_map.json"
    if path.exists(): write_json(path, clean_metadata(read_json(path)))
    for name in ("vocab.json", "added_tokens.json"):
        path = TOKENIZER_DIR / name
        if path.exists():
            contents = read_json(path)
            for old_token, new_token in RESERVED_MAPPING.items():
                if old_token in contents: contents[new_token] = contents.pop(old_token)
            write_json(path, contents)

    expected_vocab = original_vocab.copy()
    for r in promotion_records:
        del expected_vocab[r["old_token"]]
        expected_vocab[r["new_token"]] = r["token_id"]
    assert Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json")).get_vocab(with_added_tokens=True) == expected_vocab

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=True)
    assert tok.get_vocab() == expected_vocab and len(tok) == len(original)
    # Preserve native BOS (including None), reuse native ChatML and PAD.
    for marker in ("<|im_start|>", "<|im_end|>", "<|pad|>", "<|endoftext|>"):
        assert marker in original_vocab and tok.encode(marker, add_special_tokens=False) == [original_vocab[marker]]
    assert tok.bos_token_id == original.bos_token_id
    assert tok.pad_token_id == original_vocab["<|pad|>"]
    tok.eos_token = "<|im_end|>"
    tok.padding_side = "right"
    tok.chat_template = TEMPLATE
    assert tok.pad_token_id != tok.eos_token_id
    # Check wrapper tokenization of ordinary text against the raw base tokenizer.
    for text in ["Hello world!", "A\n\nB", "  Python code: f(x)", "<|im_start|>assistant\n", "नमस्ते", "é 😀"]:
        assert tok.encode(text, add_special_tokens=False) == raw_backend.encode(text, add_special_tokens=False).ids, f"Native segmentation drift: {text!r}"
    for r in promotion_records:
        tag, idx = r["new_token"], r["token_id"]
        assert tok.encode(tag, add_special_tokens=False) == [idx], tag
        assert tok.decode([idx], skip_special_tokens=True) == tag
        assert tag not in tok.all_special_tokens
    print("BOS/EOS/PAD:", tok.bos_token_id, tok.eos_token_id, tok.pad_token_id)
    print("Vocabulary unchanged:", len(tok))
    print(json.dumps(promotion_records, indent=2))
    tok.save_pretrained(TOKENIZER_DIR)
    write_json(TOKENIZER_DIR / "promotion_records.json", promotion_records)
    # Verify persistence before tokenizing data.
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=True)
    assert tok.get_vocab() == expected_vocab and tok.chat_template == TEMPLATE
    for r in promotion_records:
        assert tok.encode(r["new_token"], add_special_tokens=False) == [r["token_id"]]
        assert tok.decode([r["token_id"]], skip_special_tokens=True) == r["new_token"]
    # Hash serialized tokenizer content as well as template, to invalidate old caches.
    tokenizer_hash = hashlib.sha256((TOKENIZER_DIR / "tokenizer.json").read_bytes()).hexdigest()

    return tok, promotion_records
