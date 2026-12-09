"""Small deterministic local diagnostics; not official benchmark scores."""
import json
import re
import csv
import io
from xml.etree import ElementTree


def make_cases(suite):
    cases = []
    def add(prompt, expected, kind, **kwargs):
        cases.append(dict(prompt=prompt, expected=expected, kind=kind, **kwargs))
    names = ["Asha", "Mira", "Nikhil", "Dev", "Tara", "Kabir", "Ira", "Rohan", "Neha", "Zoya"]
    if suite == "instruct":
        for i, name in enumerate(names):
            add(f"Output only the name {name} in uppercase. No punctuation.", name.upper(), "exact")
            add(f"Answer with only the number: what is {i+8} + 4?", str(i+12), "exact")
            add(f"Write exactly three words describing a garden. Do not use the word green.", None, "words")
            add(f"List exactly two fruits, each on its own line starting with '- '. No other text.", None, "bullets")
            # Avoid repeated prompts with identical golds.
            cases[-2]["prompt"] = cases[-2]["prompt"].replace("garden", ["garden","library","beach","river","mountain","market","forest","village","school","park"][i])
            cases[-1]["prompt"] = cases[-1]["prompt"].replace("fruits", ["fruits","vegetables","colors","birds","trees","flowers","animals","cities","sports","instruments"][i])
    elif suite == "format":
        for i, name in enumerate(names):
            age = 21 + i
            add(f"{name} is {age} years old. Return only a JSON object with keys name (string) and age (integer).", {"name":name,"age":age}, "json")
            add(f"Return only a JSON array of these three integers in order: {i}, {i+3}, {i+7}.", [i,i+3,i+7], "json")
            add(f"Return only XML in the form <person><name>NAME</name><age>AGE</age></person> for {name}, age {age}.", {"name":name,"age":str(age)}, "xml")
            add(f"Return only CSV with header name,age and one data row for {name}, age {age}.", [["name","age"],[name,str(age)]], "csv")
    elif suite == "tools":
        tools = [
            {"type":"function","function":{"name":"get_weather","description":"Weather by city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
            {"type":"function","function":{"name":"lookup_train","description":"Find a train by numeric ID.","parameters":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}}},
        ]
        for i, city in enumerate(["Pune","Noida","Jaipur","Kochi","Delhi","Patna","Surat","Agra","Indore","Ranchi"]):
            add(f"Use the weather tool to get the weather in {city}.", [("get_weather", {"city":city})], "tool", tools=tools)
            add(f"Look up train number {12001+i}.", [("lookup_train", {"id":12001+i})], "tool", tools=tools)
            add(f"Look up the weather in {city} and train number {12001+i}.", [("get_weather", {"city":city}),("lookup_train", {"id":12001+i})], "tool", tools=tools)
            add(f"Reply exactly with the word {city}. Do not call any tools.", city, "no_tool", tools=tools)
    else:
        raise ValueError(suite)
    return cases


def parse_calls(text, tools):
    """Strict parser for the official LFM3 XML-style calls in this local suite.
    Schema guides primitive value interpretation; no code execution.
    """
    text = text.strip()
    calls = []
    pattern = re.compile(r"<tool_call>\s*<function=([^<>]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
    registry = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    for m in pattern.finditer(text):
        name, body = m.groups()
        args = {}
        param = re.compile(r"<parameter=([^<>]+)>\s*(.*?)\s*</parameter>", re.S)
        for p in param.finditer(body):
            key, value = p.groups()
            if key in args: raise ValueError("duplicate argument")
            typ = registry.get(name, {}).get("properties", {}).get(key, {}).get("type")
            args[key] = value if typ == "string" else json.loads(value)
        if param.sub("", body).strip(): raise ValueError("malformed arguments")
        calls.append((name, args))
    if not calls or pattern.sub("", text).strip(): raise ValueError("malformed tool calls")
    return calls


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def score(case, text):
    text = text.strip()
    kind, expected = case["kind"], case["expected"]
    try:
        if kind == "exact": return {"correct": text == expected}
        if kind == "words": return {"correct": len(text.split()) == 3 and not re.search(r"\bgreen\b", text, re.I)}
        if kind == "bullets": return {"correct": len(text.splitlines()) == 2 and all(re.fullmatch(r"- .+", l) for l in text.splitlines())}
        if kind == "no_tool": return {"correct": text == expected, "no_tool": "<tool_call>" not in text}
        if kind == "json":
            val = json.loads(text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            return {"valid": True, "correct": canonical(val) == canonical(expected)}
        if kind == "xml":
            root = ElementTree.fromstring(text)
            return {"valid": True, "correct": root.tag == "person" and [c.tag for c in root] == ["name","age"] and {c.tag:c.text for c in root} == expected}
        if kind == "csv":
            rows = list(csv.reader(io.StringIO(text), strict=True))
            return {"valid": len(rows) == 2 and all(len(r) == 2 for r in rows), "correct": rows == expected}
        if kind == "tool":
            calls = parse_calls(text, case["tools"])
            actual = sorted(canonical(c) for c in calls)
            target = sorted(canonical(c) for c in expected)
            return {"valid": True, "correct": actual == target}
    except (ValueError, TypeError, KeyError, ElementTree.ParseError, csv.Error):
        return {"valid": False, "correct": False}
    raise ValueError(kind)
