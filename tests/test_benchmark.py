from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import threading
import urllib.error
import urllib.request

import pytest

from sft import benchmark as bench
from common import ROOT


def settings(**kwargs):
    return bench.benchmark_settings({}, **kwargs)


def test_default_protocol_and_optional_suites():
    b = settings()
    assert [s for s, o in b["suites"].items() if o["enabled"]] == ["math500"]
    assert b["suites"]["ifeval"]["n"] == 1
    assert b["suites"]["math500"]["n"] == 4
    assert b["suites"]["gsm8k"]["limit"] == 1000
    assert all(b["suites"][s]["limit"] is None for s in bench.MANDATORY)
    assert b["use_cache"] is True
    for suite in ("ifeval", "math500"):
        assert b["suites"][suite]["generation"] == {
            "temperature": 1.0, "top_p": 0.95, "max_new_tokens": 8192, "thinking": True}
    assert settings(ifeval=True)["suites"]["ifeval"]["enabled"]
    assert settings()["suites"]["ifeval"]["enabled"] is False
    assert settings(gsm8k=True)["suites"]["gsm8k"]["enabled"]
    assert settings(terminal_bench=True)["suites"]["terminal_bench"]["enabled"]
    assert "harbor==0.28.0" in b["suites"]["terminal_bench"]["command"]
    assert b["suites"]["terminal_bench"]["max_turns"] is None
    assert settings()["suites"]["gsm8k"]["enabled"] is False


@pytest.mark.parametrize("mutation", ("disabled", "limited", "cache"))
def test_reject_shortened_mandatory_protocol(tmp_path, mutation):
    import yaml
    b = yaml.safe_load((ROOT / "configs/benchmark.yaml").read_text())
    if mutation == "disabled":
        b["suites"]["math500"]["enabled"] = False
    elif mutation == "limited":
        b["suites"]["math500"]["limit"] = 20
    else:
        b["use_cache"] = "true"
    p = tmp_path / "protocol.yaml"
    p.write_text(yaml.safe_dump(b))
    with pytest.raises(ValueError):
        settings(config_path=p)


def test_all_model_profiles_use_the_same_protocol():
    import yaml
    for p in (ROOT / "configs").glob("*.yaml"):
        if p.name == "benchmark.yaml":
            continue
        c = yaml.safe_load(p.read_text())
        assert c["benchmark_config"] == "configs/benchmark.yaml"
        assert "benchmark" not in c


def test_freeze_uses_mandatory_math_and_optional_ifeval_and_gsm8k(monkeypatch):
    import datasets
    import huggingface_hub
    calls = []

    class Rows:
        def __init__(self, repo, size):
            self.repo, self.size = repo, size

        def __len__(self):
            return self.size

        def select(self, selection):
            return Rows(self.repo, len(selection))

        def __iter__(self):
            for i in range(self.size):
                if self.repo == "google/IFEval":
                    yield {"prompt": f"Instruction {i}", "instruction_id_list": [], "kwargs": []}
                elif self.repo == "HuggingFaceH4/MATH-500":
                    yield {"problem": f"Problem {i}", "answer": "42"}
                else:
                    yield {"question": f"Question {i}", "answer": "Reasoning #### 42"}

    sizes = {meta[0]: meta[3] for meta in bench.DATASETS.values()}

    def load(repo, subset, **kwargs):
        calls.append((repo, kwargs))
        return Rows(repo, sizes[repo])

    monkeypatch.setattr(datasets, "load_dataset", load)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(
        dataset_info=lambda *a, **kw: SimpleNamespace(sha="pinned-sha")))
    c = {"benchmark": settings()}
    frozen = bench.freeze_cases(c)
    assert {s: len(v) for s, v in frozen["cases"].items()} == {"math500": 500}
    assert all(repo == "HuggingFaceH4/MATH-500" for repo, _ in calls)
    assert len(frozen["cases"]["math500"]) * c["benchmark"]["suites"]["math500"]["n"] == 2000
    assert all(options["revision"] == "pinned-sha" for _, options in calls)
    c["benchmark"] = settings(ifeval=True)
    assert {s: len(v) for s, v in bench.freeze_cases(c)["cases"].items()} == {"ifeval": 541, "math500": 500}
    c["benchmark"] = settings(gsm8k=True)
    c["benchmark"]["suites"]["gsm8k"]["limit"] = 1000
    assert len(bench.freeze_cases(c)["cases"]["gsm8k"]) == 1000


def test_math_only_skips_ifeval_dependencies_and_nltk_setup(tmp_path, monkeypatch):
    import builtins
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name.split(".")[0] in ("nltk", "lm_eval", "langdetect"):
            pytest.fail("Math-only benchmarking attempted IFEval setup")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    bench.ensure_scorers(tmp_path, 42, ifeval=False)
    assert not (tmp_path / "nltk_data_path.txt").exists()


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self):
        self.thinking = []

    def get_vocab(self):
        return {"pad": 0, "eos": 2, "x": 8, "y": 9}

    def apply_chat_template(self, messages, **kwargs):
        self.thinking.append(kwargs["enable_thinking"])
        if kwargs.get("return_tensors"):
            import torch
            return {"input_ids": torch.tensor([[8, 9]]),
                    "attention_mask": torch.tensor([[1, 1]])}
        return {"input_ids": [8, 9], "attention_mask": [1, 1]}

    def decode(self, tokens, **kwargs):
        return r"reason</think>\boxed{42}"


@pytest.mark.parametrize("use_cache", (False, True))
def test_local_generation_passes_the_cache_setting_and_no_hidden_top_k(use_cache):
    import torch
    tok = Tokenizer()
    seen = {}

    class Model:
        config = SimpleNamespace(vocab_size=16)

        def generate(self, **kwargs):
            seen.update(kwargs)
            return torch.tensor([[8, 9, 10, 11, 2]])

    generator = bench.LocalGenerator(Model(), tok, 16384, device="cpu", use_cache=use_cache)
    output = generator([{"role": "user", "content": "Question"}],
                       settings()["suites"]["ifeval"], 123)
    assert tok.thinking == [True]
    assert seen["do_sample"] is True and seen["use_cache"] is use_cache
    assert seen["temperature"] == 1.0 and seen["top_p"] == 0.95
    assert seen["top_k"] == 0 and seen["num_beams"] == 1
    assert seen["num_return_sequences"] == 1 and seen["max_new_tokens"] == 8192
    assert output["final"] == r"\boxed{42}" and output["eos"]
    assert output["thinking_syntax_ok"] and not output["hit_token_limit"]
    with pytest.raises(ValueError, match="Context exceeds"):
        bench.LocalGenerator(Model(), tok, 8193, device="cpu")(
            [{"role": "user", "content": "Question"}], settings()["suites"]["ifeval"], 123)


def output(final):
    return {"raw": "reason</think>" + final, "final": final, "thinking_syntax_ok": True,
            "eos": True, "generated_tokens": 10, "prompt_tokens": 2, "hit_token_limit": False}


def test_math_accuracy_counts_all_2000_responses_not_best_of_four(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "evaluate_case", lambda suite, case, final, valid: {
        "correct": valid and final == case["expected"], "parsed": True})
    monkeypatch.setattr(bench.os, "fsync", lambda fd: None)
    calls = []

    def generate(messages, options, seed):
        sample = len(calls) % 4
        calls.append(seed)
        return output("42" if sample == 0 else "99")

    cases = [{"prompt": f"Problem {i}", "expected": "42"} for i in range(500)]
    result = bench.run_suite("math500", cases, settings()["suites"]["math500"],
                             tmp_path / "math500.jsonl", generate, 42)
    assert len(calls) == len(set(calls)) == 2000
    assert result["n"] == 2000 and result["n_cases"] == 500
    assert result["samples_per_case"] == 4 and result["correct_count"] == 500
    assert result["accuracy"] == result["correct"] == 0.25


def test_resume_inside_a_four_sample_problem_preserves_samples_and_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "evaluate_case", lambda *args: {"correct": True, "parsed": True})
    cases = [{"prompt": "P", "expected": "42"}]
    path = tmp_path / "math500.jsonl"
    seeds = []

    def interrupted(messages, options, seed):
        if len(seeds) == 2:
            raise KeyboardInterrupt
        seeds.append(seed)
        return output("42")

    options = settings()["suites"]["math500"]
    with pytest.raises(KeyboardInterrupt):
        bench.run_suite("math500", cases, options, path, interrupted, 42)
    prefix = path.read_bytes()

    def resumed(messages, options, seed):
        seeds.append(seed)
        return output("42")

    result = bench.run_suite("math500", cases, options, path, resumed, 42)
    assert path.read_bytes().startswith(prefix)
    assert seeds == [bench.sample_seed(42, "math500", 0, i) for i in range(4)]
    assert result["n"] == 4 and result["accuracy"] == 1
    assert len(bench.read_samples(path, cases, 4, 42, "math500")) == 4


def test_resume_repairs_only_a_partial_tail_and_rejects_duplicate_samples(tmp_path):
    case = {"prompt": "P", "expected": "42"}
    row = {"case_index": 0, "sample_index": 0, "seed": bench.sample_seed(42, "math500", 0, 0),
           "case": case, "raw": "42", "final": "42", "scores": {"correct": True}}
    valid = (json.dumps(row) + "\n").encode()
    path = tmp_path / "math500.jsonl"
    path.write_bytes(valid + b'{"case_index":')
    assert bench.read_samples(path, [case], 4, 42, "math500", repair=True) == [row]
    assert path.read_bytes() == valid
    assert next(tmp_path.glob("*.partial-*")).read_bytes() == b'{"case_index":'
    path.write_bytes(valid + valid)
    with pytest.raises(ValueError, match="Saved sample mismatch"):
        bench.read_samples(path, [case], 4, 42, "math500", repair=True)
    assert path.read_bytes() == valid + valid


def test_old_protocol_is_rejected_before_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "load_config", lambda _: {
        "seed": 42, "output_dir": str(tmp_path), "attn_implementation": "sdpa"})
    monkeypatch.setattr(bench, "prepared_manifest", lambda c: (tmp_path, {}))
    (tmp_path / "frozen.json").write_text(json.dumps({"contract": {"protocol_version": 1}}))
    monkeypatch.setattr("sys.argv", ["benchmark", "--config", "unused", "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="Frozen protocol"):
        bench.main()


def test_only_one_process_can_append_to_a_stage(tmp_path):
    with bench.stage_lock(tmp_path):
        with pytest.raises(ValueError, match="already using"):
            with bench.stage_lock(tmp_path):
                pytest.fail("A second writer acquired the same stage")
    with bench.stage_lock(tmp_path):
        pass


def test_terminal_config_routes_the_local_checkpoint_through_harbor(tmp_path):
    b = settings(terminal_bench=True)
    options = b["suites"]["terminal_bench"]
    config = bench.terminal_job_config(options, "http://127.0.0.1:8765/v1", tmp_path, b["max_context"])
    assert config["datasets"] == [{"name": "terminal-bench", "version": "2.0"}]
    assert config["environment"]["type"] == "docker"
    assert config["n_samples"] == config["n_concurrent_trials"] == 1
    agent = config["agents"][0]
    assert agent["name"] == "terminus-2" and agent["model_name"] == "openai/olmicro-local"
    assert agent["kwargs"]["api_base"] == "http://127.0.0.1:8765/v1"
    assert agent["kwargs"]["llm_call_kwargs"] == {
        "temperature": 1.0, "top_p": 0.95, "max_tokens": 8192}
    assert agent["kwargs"]["model_info"]["max_input_tokens"] == 8192


def test_terminal_summary_keeps_error_trials_in_the_denominator(tmp_path):
    for i, reward in enumerate((1, 0, None)):
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / "result.json").write_text(json.dumps({
            "task_name": str(i), "trial_name": str(i), "reward_valid": reward is not None,
            "exception_info": None if reward is not None else {"exception_type": "TestError"},
            "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        }))
    summary = bench.terminal_summary(tmp_path, 3)
    assert summary["n"] == 3 and summary["n_errors"] == 1
    assert summary["success_count"] == 1 and summary["accuracy"] == 1 / 3
    with pytest.raises(ValueError, match="trial results"):
        bench.terminal_summary(tmp_path, 89)


def test_terminal_chat_bridge_uses_local_generation_and_keeps_reasoning_separate(tmp_path):
    seen = []

    class Generator:
        cancel = threading.Event()

        def __call__(self, messages, options, seed):
            seen.append((messages, options, seed))
            return output('{"commands":[],"task_complete":true}')

    generator = Generator()
    options = deepcopy(settings()["suites"]["terminal_bench"])
    options["port"] = 0
    with bench.terminal_model_api(generator, options, tmp_path, 42) as url:
        data = json.dumps({"model": "olmicro-local", "stream": False, "n": 1,
                           "messages": [{"role": "user", "content": "Inspect files"}]}).encode()
        request = urllib.request.Request(url + "/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            result = json.load(response)
        assert result["choices"][0]["message"]["content"] == '{"commands":[],"task_complete":true}'
        assert result["choices"][0]["message"]["reasoning_content"] == "reason"
        assert result["usage"]["total_tokens"] == 12
        with urllib.request.urlopen(url.removesuffix("/v1") + "/health") as response:
            assert json.load(response)["use_cache"] is False
    assert generator.cancel.is_set()
    assert seen[0][1]["generation"]["thinking"] is True
    assert seen[0][1]["generation"]["max_new_tokens"] == 8192
    assert seen[0][2] == bench.sample_seed(42, "terminal_bench", 0, 0)
    record = json.loads((tmp_path / "terminal-requests.jsonl").read_text())
    assert record["use_cache"] is False
