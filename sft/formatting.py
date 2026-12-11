import json, re
from common.tokenizer import PROTOCOL_MARKERS

def json_value(value, default):
    if value is None:
        return default
    return json.loads(value) if isinstance(value, str) else value

def normalize_row(row):
    messages = []
    sources = json_value(row["messages"], [])
    if not isinstance(sources, list):
        raise ValueError("messages must be a list")
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("each message must be a mapping")
        m = {k: v for k, v in source.items() if v is not None}
        m.setdefault("content", "")
        if not isinstance(m["content"], str):
            raise ValueError("text_only_content")
        if m["role"] not in {"system", "user", "assistant", "tool"}:
            raise ValueError("unsupported_role")
        if m["role"] == "assistant":
            # Accommodate both split reasoning_content and inline think tags.
            if not m.get("reasoning_content") and isinstance(m["content"], str):
                match = re.match(r"^\s*<think>(.*?)</think>(.*)$", m["content"], re.S)
                if match:
                    m["reasoning_content"], m["content"] = match.groups()
            m.setdefault("reasoning_content", "")
            if not isinstance(m["reasoning_content"], str):
                raise ValueError("text_only_reasoning")
            calls = json_value(m.get("tool_calls"), [])
            if not isinstance(calls, list):
                raise ValueError("tool_calls must be a list")
            if calls:
                normalized = []
                for call in calls:
                    fn = dict(call["function"])
                    fn["arguments"] = json_value(fn.get("arguments"), {})
                    if not isinstance(fn["arguments"], dict):
                        raise ValueError("arguments must be a mapping")
                    if not re.fullmatch(r"[A-Za-z0-9_-]+", fn["name"]):
                        raise ValueError("invalid_function_name")
                    for key, value in fn["arguments"].items():
                        if not isinstance(key, str) or not key or any(x in key for x in "<>\n\r"):
                            raise ValueError("invalid_argument_name")
                        if isinstance(value, str) and any(tag in value for tag in PROTOCOL_MARKERS):
                            raise ValueError("protocol_marker_in_argument")
                    normalized.append(dict(call, function=fn))
                m["tool_calls"] = normalized
            else:
                m.pop("tool_calls", None)
        messages.append(m)
    tools = json_value(row.get("tools"), [])
    if not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools):
        raise ValueError("tools must be a list of mappings")
    if any(m["role"] != "assistant" and m.get("reasoning_content") for m in messages):
        raise ValueError("reasoning_content requires an assistant message")
    if any(m["role"] == "system" for m in messages[1:]):
        raise ValueError("noninitial_system")
    for m in messages:
        for text in (m["content"], m.get("reasoning_content", "")):
            if any(tag in text for tag in PROTOCOL_MARKERS):
                raise ValueError("protocol_marker_in_content")
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("conversation must end with assistant")
    if not any(m["role"] == "user" for m in messages):
        raise ValueError("missing user")
    # xLAM no-call rows with no textual answer are not useful direct-answer targets.
    if any(m["role"] == "assistant" and not (m.get("content") or m.get("reasoning_content") or m.get("tool_calls")) for m in messages):
        raise ValueError("empty_assistant_target")
    return messages, tools

def encode_row(row, tok):
    messages, tools = normalize_row(row)
    enc = tok.apply_chat_template(
        messages, tools=tools or None,
        enable_thinking=bool(row.get("enable_thinking", False)),
        add_generation_prompt=False, tokenize=True, return_dict=True,
        return_assistant_tokens_mask=True, truncation=False,
    )
    ids, mask = list(enc["input_ids"]), list(enc["assistant_masks"])
    if len(ids) != len(mask) or not any(mask[1:]):
        raise ValueError("invalid assistant mask")
    expected = sum(m["role"] == "assistant" for m in messages)
    actual = sum(i == tok.eos_token_id and bool(m) for i,m in zip(ids,mask))
    if actual != expected:
        raise ValueError(f"assistant EOS count {actual} != {expected}")
    labels = [i if m else -100 for i,m in zip(ids,mask)]
    labels[0] = -100
    return {"input_ids": ids, "labels": labels}


def assert_prefixes(row, tok):
    messages, tools = normalize_row(row)
    for i, m in enumerate(messages):
        if m['role'] != 'assistant': continue
        kwargs = dict(tools=tools or None, enable_thinking=bool(m.get('reasoning_content')), tokenize=True, return_dict=True)
        prefix = tok.apply_chat_template(messages[:i], add_generation_prompt=True, **kwargs)['input_ids']
        full = tok.apply_chat_template(messages[:i+1], add_generation_prompt=False, **kwargs)['input_ids']
        assert full[:len(prefix)] == prefix, f'Prefix mismatch at assistant {i}'

def preflight(tok):
    tools = [{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
    user = {"role":"user","content":"USER_SENTINEL"}
    direct = {"role":"assistant","content":"FINAL_SENTINEL","reasoning_content":""}
    call = {"role":"assistant","content":"","reasoning_content":"REASON_SENTINEL","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Noida"}}}]}
    result = {"role":"tool","name":"get_weather","content":"RESULT_SENTINEL"}
    for messages, registry in [([user,direct],[]), ([user,dict(direct,reasoning_content="\nREASON_SENTINEL")],[]), ([user,call],tools), ([user,call,result,direct],tools), ([user,dict(call,tool_calls=call['tool_calls']*2)],tools)]:
        row = {'messages':[{'role':'system','content':'SYSTEM_SENTINEL'}]+messages,'tools':registry}
        assert_prefixes(row,tok)
        e=encode_row(row,tok)
        visible=tok.decode([x for x in e['labels'] if x!=-100],skip_special_tokens=False)
        assert not any(x in visible for x in ('SYSTEM_SENTINEL','USER_SENTINEL','RESULT_SENTINEL','<tools>','<tool_response>'))
        if direct in messages: assert 'FINAL_SENTINEL' in visible
        if call in messages: assert 'REASON_SENTINEL' in visible and '<function=get_weather>' in visible
    print('Synthetic token-prefix and mask preflight passed')
