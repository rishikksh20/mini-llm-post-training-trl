"""Config-driven, resumable benchmarks with FP16 sampled generation."""
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time

import yaml

from common import ROOT, digest, file_hash, gpu_check, read_json, versions, write_json
from common.config import load_config, parser, prepared_manifest
from common.model import load_base, load_checkpoint, report_backends
from common.tokenizer import unassigned_token_ids

from .bench_cases import score

MANDATORY = ("math500",)
SUITES = ("ifeval", *MANDATORY, "gsm8k", "terminal_bench")
DATASETS = {
    "ifeval": ("google/IFEval", None, "train", 541),
    "math500": ("HuggingFaceH4/MATH-500", None, "test", 500),
    "gsm8k": ("openai/gsm8k", "main", "test", 1319),
}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


@contextmanager
def stage_lock(out):
    import fcntl
    with (Path(out) / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A benchmark process is already using this output stage") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def benchmark_settings(c, config_path=None, gsm8k=False, terminal_bench=False, ifeval=False):
    """Resolve the one shared protocol; model/training settings stay separate."""
    path = Path(config_path or c.get("benchmark_config", ROOT / "configs/benchmark.yaml"))
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    b = yaml.safe_load(path.read_text())
    if b.get("protocol_version") != 3 or type(b.get("use_cache")) is not bool:
        raise ValueError("Benchmark protocol_version must be 3 and use_cache must be a boolean")
    if set(b.get("suites", {})) != set(SUITES):
        raise ValueError(f"Configure these suites: {', '.join(SUITES)}")
    b = deepcopy(b)
    for suite in MANDATORY:
        if b["suites"][suite].get("enabled") is not True:
            raise ValueError(f"{suite} is mandatory")
        if b["suites"][suite].get("limit") is not None:
            raise ValueError(f"{suite} must use the entire dataset (limit: null)")
    if ifeval:
        b["suites"]["ifeval"]["enabled"] = True
    if gsm8k:
        b["suites"]["gsm8k"]["enabled"] = True
    if terminal_bench:
        b["suites"]["terminal_bench"]["enabled"] = True
    for suite, options in b["suites"].items():
        if type(options.get("enabled")) is not bool:
            raise ValueError(f"{suite}.enabled must be a boolean")
        if type(options.get("n")) is not int or options["n"] < 1:
            raise ValueError(f"{suite}.n must be a positive integer")
        generation = {**b["generation"], **options.get("generation", {})}
        if not math.isfinite(generation["temperature"]) or generation["temperature"] <= 0:
            raise ValueError("Sampling temperature must be positive and finite")
        if not 0 < generation["top_p"] <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if type(generation["max_new_tokens"]) is not int or generation["max_new_tokens"] < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if type(generation["thinking"]) is not bool:
            raise ValueError("thinking must be a boolean")
        if b["max_context"] <= generation["max_new_tokens"]:
            raise ValueError("max_context must leave room for the prompt plus output")
        options["generation"] = generation
        limit = options.get("limit")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"{suite}.limit must be null or a positive integer")
    terminal = b["suites"]["terminal_bench"]
    if terminal["n_concurrent"] != 1:
        raise ValueError("The local Terminal-Bench model bridge requires n_concurrent: 1")
    if not isinstance(terminal["command"], list) or not terminal["command"]:
        raise ValueError("terminal_bench.command must be a command argument list")
    if not 1 <= terminal["port"] <= 65535:
        raise ValueError("terminal_bench.port must be a fixed port in 1..65535 for resume")
    return b


def freeze_cases(c):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    result, revisions = {}, {}
    for suite, options in c["benchmark"]["suites"].items():
        if not options["enabled"] or suite == "terminal_bench":
            continue
        repo, subset, split, expected = DATASETS[suite]
        sha = HfApi().dataset_info(repo, revision=options.get("revision", "main")).sha
        ds = load_dataset(repo, subset, split=split, revision=sha)
        if len(ds) != expected:
            raise ValueError(f"{suite}: expected {expected} dataset rows, got {len(ds)}")
        if options.get("limit") is not None:
            ds = ds.select(range(min(options["limit"], len(ds))))
        rows = []
        for row in ds:
            if suite == "ifeval":
                rows.append({"prompt": row["prompt"], "doc": row})
            elif suite == "math500":
                rows.append({"prompt": row["problem"] + "\nGive the final answer in \\boxed{}.",
                             "expected": row["answer"]})
            else:
                rows.append({"prompt": row["question"] + "\nGive the final numeric answer in \\boxed{}.",
                             "expected": row["answer"].split("####")[-1].strip()})
        result[suite], revisions[suite] = rows, sha
    return {"cases": result, "revisions": revisions}


def parse_completion(text, thinking):
    # The prompt already contains the opening tag, or the empty think block.
    if thinking:
        if text.count("</think>") != 1 or "<think>" in text:
            return "", False
        return text.split("</think>", 1)[1].strip(), True
    return text.strip(), not ("<think>" in text or "</think>" in text)


def summarize(items):
    # Instruction accuracy is pooled over instructions, not per-prompt means.
    values = defaultdict(list)
    for item in items:
        for key, value in item.items():
            values[key].extend(value if isinstance(value, list) else [value])
    return {"n": len(items), **{key: sum(v) / len(v) for key, v in values.items() if v}}


def evaluate_case(suite, case, final, valid_mode):
    if suite == "ifeval":
        from lm_eval.tasks.ifeval.utils import process_results
        return process_results(case["doc"], [final if valid_mode else ""])
    if suite in ("math500", "gsm8k"):
        from math_verify import parse, verify
        expected = case["expected"].replace(",", "") if suite == "gsm8k" else case["expected"]
        gold = parse(r"\boxed{" + expected + "}")
        pred = parse(final) if valid_mode else []
        return {"correct": bool(gold and pred and verify(gold, pred)), "parsed": bool(pred)}
    result = score(case, final if valid_mode else "")
    if suite == "format" or (suite == "tools" and case["kind"] == "tool"):
        result.setdefault("valid", False)
    return result


def sample_seed(base_seed, suite, case_index, sample_index):
    return int(digest([base_seed, suite, case_index, sample_index])[:8], 16)


def generation_kwargs(options, use_cache=False):
    g = options["generation"]
    return {
        "do_sample": True, "temperature": g["temperature"], "top_p": g["top_p"],
        "top_k": 0, "num_beams": 1, "num_return_sequences": 1,
        "max_new_tokens": g["max_new_tokens"], "use_cache": use_cache,
    }


def read_samples(path, cases, n, base_seed, suite, repair=False):
    """Validate an ordered sample prefix before reusing it; never skip scored rows."""
    path = Path(path)
    if not path.exists():
        return []
    data, rows, offset = path.read_bytes(), [], 0
    lines = data.splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(f"Invalid saved result in {path}, line {index + 1}")
            if not repair:
                break
            backup = path.with_name(path.name + f".partial-{time.time_ns()}")
            backup.write_bytes(line)
            with path.open("r+b") as f:
                f.truncate(offset)
            break
        case_index, sample_index = divmod(len(rows), n)
        if (case_index >= len(cases) or row.get("case_index") != case_index
                or row.get("sample_index") != sample_index
                or row.get("case") != cases[case_index]
                or row.get("seed") != sample_seed(base_seed, suite, case_index, sample_index)
                or not {"raw", "final", "scores"} <= row.keys()):
            raise ValueError(f"Saved sample mismatch in {path}, line {index + 1}")
        rows.append(row)
        offset += len(line)
    if repair and rows and data and not data.endswith(b"\n") and offset == len(data):
        with path.open("ab") as f:
            f.write(b"\n")
    return rows


def suite_summary(rows, cases, n):
    result = summarize([row["scores"] for row in rows])
    result.update(n_cases=len({row["case_index"] for row in rows}),
                  n_expected_cases=len(cases), samples_per_case=n,
                  n_expected_samples=len(cases) * n)
    if rows and "correct" in rows[0]["scores"]:
        result["correct_count"] = sum(row["scores"]["correct"] for row in rows)
        result["accuracy"] = result["correct_count"] / len(rows)
    return result


def run_suite(suite, cases, options, path, generate, base_seed, on_progress=None):
    from tqdm import tqdm
    n = options["n"]
    rows = read_samples(path, cases, n, base_seed, suite, repair=True)
    total = len(cases) * n
    with Path(path).open("a", encoding="utf-8") as f:
        for position in tqdm(range(len(rows), total), total=total, initial=len(rows), desc=suite):
            case_index, sample_index = divmod(position, n)
            seed = sample_seed(base_seed, suite, case_index, sample_index)
            case = cases[case_index]
            output = generate([{"role": "user", "content": case["prompt"]}], options, seed)
            metrics = evaluate_case(suite, case, output["final"], output["thinking_syntax_ok"])
            metrics.update({key: output[key] for key in
                            ("thinking_syntax_ok", "eos", "generated_tokens", "hit_token_limit")})
            row = {"case_index": case_index, "sample_index": sample_index, "seed": seed,
                   "case": case, "raw": output["raw"], "final": output["final"], "scores": metrics}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            rows.append(row)
            if on_progress:
                on_progress(suite, len(rows), total)
    return suite_summary(rows, cases, n)


class LocalGenerator:
    def __init__(self, model, tokenizer, max_context, device="cuda", use_cache=False):
        self.model, self.tokenizer = model, tokenizer
        self.max_context, self.device = max_context, device
        self.use_cache = use_cache
        self.suppressed = sorted(unassigned_token_ids(tokenizer, model.config.vocab_size))
        self.cancel = threading.Event()

    def __call__(self, messages, options, seed):
        import torch
        from transformers import set_seed, StoppingCriteria, StoppingCriteriaList
        owner = self

        class Cancelled(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return owner.cancel.is_set()

        g, tok = options["generation"], self.tokenizer
        enc = tok.apply_chat_template(
            messages, enable_thinking=g["thinking"], add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in enc.items()
                  if key in ("input_ids", "attention_mask")}
        size = inputs["input_ids"].shape[1]
        if size + g["max_new_tokens"] > self.max_context:
            raise ValueError(f"Context exceeds cap: {size}+{g['max_new_tokens']}>{self.max_context}")
        set_seed(seed)
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs, **generation_kwargs(options, self.use_cache), eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id, suppress_tokens=self.suppressed or None,
                stopping_criteria=StoppingCriteriaList([Cancelled()]),
            )[0, size:].tolist()
        eos = bool(tokens and tokens[-1] == tok.eos_token_id)
        raw = tok.decode(tokens[:-1] if eos else tokens, skip_special_tokens=False)
        final, valid = parse_completion(raw, g["thinking"])
        return {"raw": raw, "final": final, "thinking_syntax_ok": valid, "eos": eos,
                "generated_tokens": len(tokens), "prompt_tokens": size,
                "hit_token_limit": not eos and len(tokens) == g["max_new_tokens"]}


def validate_prompts(tokenizer, cases, b):
    sizes = {}
    for suite, rows in cases.items():
        options = b["suites"][suite]
        lengths = [len(tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            enable_thinking=options["generation"]["thinking"], add_generation_prompt=True,
            tokenize=True, return_dict=True,
        )["input_ids"]) for row in rows]
        maximum = max(lengths, default=0)
        if maximum + options["generation"]["max_new_tokens"] > b["max_context"]:
            raise ValueError(f"{suite} prompts plus output exceed max_context; no prompt was truncated")
        sizes[suite] = {"cases": len(rows), "samples": len(rows) * options["n"],
                        "max_prompt_tokens": maximum}
    return sizes


def ensure_scorers(out, seed, ifeval=True):
    from math_verify import parse, verify
    if not ifeval:
        return
    cache = Path(out) / "nltk_data_path.txt"
    if cache.exists():
        os.environ["NLTK_DATA"] = cache.read_text().strip()
    import nltk
    from lm_eval.tasks.ifeval.utils import process_results
    from langdetect import DetectorFactory
    DetectorFactory.seed = seed
    if os.environ.get("NLTK_DATA"):
        nltk.data.path.insert(0, os.environ["NLTK_DATA"])
    try:
        nltk.sent_tokenize("First sentence. Second sentence.")
    except (LookupError, PermissionError):
        directory = tempfile.mkdtemp(prefix="olmicro-nltk-", dir="/tmp")
        os.environ["NLTK_DATA"] = directory
        nltk.data.path.insert(0, directory)
        cache.write_text(directory + "\n")
        for package in ("punkt", "punkt_tab"):
            if not nltk.download(package, download_dir=directory, raise_on_error=True):
                raise RuntimeError(f"Cannot install NLTK resource: {package}")
        nltk.sent_tokenize("First sentence. Second sentence.")


def checkpoint_identity(stage, checkpoint, c, manifest):
    if stage == "pre":
        return {"base": c["model"], "revision": manifest["model_sha"]}
    checkpoint = Path(checkpoint)
    weights = sorted(checkpoint.glob("*.safetensors"))
    if not weights:
        raise ValueError(f"No safetensors weights in {checkpoint}")
    config_files = [checkpoint / "config.json", checkpoint / "tokenizer.json"]
    config_files += list(checkpoint.glob("*.py")) + list(checkpoint.glob("generation_config.json"))
    return {"path": str(checkpoint.resolve()), "files": {p.name: file_hash(p) for p in weights + config_files}}


def load_model(stage, checkpoint, c, prep, manifest, tok):
    import torch
    if stage == "pre":
        # Initialize promoted rows in FP32 so pretraining and SFT start with the same vectors.
        model = load_base(c, prep, manifest, tok).to(dtype=torch.float16)
    else:
        ck = Path(checkpoint)
        paths = (ck / "posttrain_provenance.json", ck / "sft_provenance.json", ck.parent / "run_config.json")
        provenance = next((read_json(path) for path in paths if path.is_file()), {})
        if provenance.get("prepared_manifest") != manifest:
            raise ValueError("Checkpoint belongs to different prepared data")
        model = load_checkpoint(ck, tok, torch.float16, c["attn_implementation"])
    report_backends(model)
    return model.to(device="cuda").eval()


def heldout_metrics(model, prep):
    import torch
    from datasets import load_from_disk
    from tqdm import tqdm
    data = load_from_disk(str(prep / "dataset"))["validation"]
    loss_sum = correct = count = 0
    with torch.inference_mode():
        for row in tqdm(data, desc="Held-out NLL"):
            ids = torch.tensor([row["input_ids"]], device="cuda")
            labels = torch.tensor(row["labels"][1:], device="cuda")
            mask = labels != -100
            positions = mask.nonzero(as_tuple=True)[0]
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                           use_cache=False, logits_to_keep=positions).logits[0].float()
            targets = labels[mask]
            loss_sum += torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item()
            correct += (logits.argmax(-1) == targets).sum().item()
            count += targets.numel()
    return {"n": len(data), "supervised_tokens": count, "nll": loss_sum / count,
            "perplexity": math.exp(min(loss_sum / count, 700)), "token_accuracy": correct / count}


def terminal_preflight(options):
    if not shutil.which(options["command"][0]):
        raise RuntimeError("Terminal-Bench command unavailable: " + options["command"][0]
                           + "; install uv or configure terminal_bench.command")
    if not shutil.which("docker"):
        raise RuntimeError("Terminal-Bench requires Docker")
    check = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                           capture_output=True, text=True, timeout=30)
    if check.returncode:
        raise RuntimeError("Terminal-Bench cannot reach the Docker daemon: " + check.stderr.strip())


def terminal_job_config(options, api_base, out, max_context):
    """Use the official Harbor/Terminus-2 harness, not synthetic shell prompts."""
    g = options["generation"]
    return {
        "schema_version": 2, "job_name": "terminal-bench",
        "jobs_dir": str((Path(out) / "terminal-jobs").resolve()),
        "n_samples": options["n"], "n_concurrent_trials": options["n_concurrent"],
        "timeout_multiplier": options["timeout_multiplier"],
        "environment": {"type": "docker", "delete": True},
        "datasets": [{"name": options["dataset"], "version": options["version"]}],
        "agents": [{
            "name": "terminus-2", "model_name": "openai/olmicro-local",
            "kwargs": {
                "api_base": api_base, "temperature": g["temperature"],
                "max_turns": options["max_turns"], "enable_summarize": True,
                "llm_kwargs": {"api_key": "local-only"},
                "llm_call_kwargs": {"temperature": g["temperature"], "top_p": g["top_p"],
                                    "max_tokens": g["max_new_tokens"]},
                "model_info": {
                    "max_input_tokens": max_context - g["max_new_tokens"],
                    "max_output_tokens": g["max_new_tokens"],
                    "input_cost_per_token": 0, "output_cost_per_token": 0,
                    "cache_creation_input_token_cost": 0, "cache_read_input_token_cost": 0,
                    "litellm_provider": "openai", "mode": "chat",
                },
            },
        }],
    }


@contextmanager
def terminal_model_api(generate, options, out, base_seed):
    """A loopback OpenAI chat endpoint for Harbor, backed by the same HF generator."""
    log = Path(out) / "terminal-requests.jsonl"
    use_cache = getattr(generate, "use_cache", False)
    counter = len(log.read_text().splitlines()) if log.exists() else 0
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [
                    {"id": "olmicro-local", "object": "model", "owned_by": "local"}]})
            elif self.path == "/health":
                self.send_json(200, {"use_cache": use_cache})
            else:
                self.send_json(404, {"error": {"message": "Unknown endpoint"}})

        def do_POST(self):
            nonlocal counter
            if self.path != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "Unknown endpoint"}})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 2 * 1024 * 1024:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(size))
                if request.get("stream") or request.get("n", 1) != 1:
                    raise ValueError("Harbor bridge supports non-streaming n=1 chat requests")
                messages = []
                for message in request["messages"]:
                    item = dict(message)
                    content = item.get("content", "")
                    if isinstance(content, list):
                        if any(part.get("type") != "text" for part in content):
                            raise ValueError("Only text messages are supported")
                        content = "".join(part["text"] for part in content)
                    if not isinstance(content, str) or item["role"] not in ("system", "user", "assistant", "tool"):
                        raise ValueError("Unsupported chat message")
                    item["content"] = content
                    messages.append(item)
                if not messages:
                    raise ValueError("At least one message is required")
                call_options = deepcopy(options)
                requested = request.get("max_completion_tokens") or request.get("max_tokens")
                if requested is not None:
                    if type(requested) is not int or requested < 1:
                        raise ValueError("Invalid output token budget")
                    call_options["generation"]["max_new_tokens"] = min(
                        requested, options["generation"]["max_new_tokens"])
                with lock:
                    seed = sample_seed(base_seed, "terminal_bench", counter, 0)
                    output = generate(messages, call_options, seed)
                    reasoning = (output["raw"].split("</think>", 1)[0]
                                 if call_options["generation"]["thinking"] and output["thinking_syntax_ok"] else "")
                    choice = {"index": 0, "message": {"role": "assistant", "content": output["final"],
                                                      "reasoning_content": reasoning},
                              "finish_reason": "stop" if output["eos"] else "length"}
                    response = {
                        "id": f"chatcmpl-local-{counter}", "object": "chat.completion",
                        "created": int(time.time()), "model": "olmicro-local", "choices": [choice],
                        "usage": {"prompt_tokens": output["prompt_tokens"],
                                  "completion_tokens": output["generated_tokens"],
                                  "total_tokens": output["prompt_tokens"] + output["generated_tokens"]},
                    }
                    with log.open("a") as f:
                        f.write(json.dumps({"request_index": counter, "seed": seed, "use_cache": use_cache,
                                            "generation": call_options["generation"], "output": output}) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    counter += 1
                self.send_json(200, response)
            except (ValueError, KeyError, TypeError) as error:
                self.send_json(400, {"error": {"message": str(error), "type": "invalid_request_error"}})
            except Exception as error:
                self.send_json(500, {"error": {"message": str(error), "type": "model_error"}})

    server = ThreadingHTTPServer(("127.0.0.1", options["port"]), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        generate.cancel.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def terminal_summary(job_dir, expected_trials):
    trials = [read_json(p) for p in sorted(Path(job_dir).glob("*/result.json"))]
    trials = [trial for trial in trials if "task_name" in trial and "trial_name" in trial]
    if len(trials) != expected_trials:
        raise ValueError(f"Terminal-Bench has {len(trials)}/{expected_trials} trial results")
    rewards, errors = [], 0
    for trial in trials:
        reward = (trial.get("verifier_result") or {}).get("rewards") or {}
        valid = trial.get("reward_valid", not trial.get("exception_info"))
        errors += int(bool(trial.get("exception_info")) or not valid or "reward" not in reward)
        if not valid or "reward" not in reward:
            rewards.append(0.0)
        else:
            value = float(reward["reward"])
            if not math.isfinite(value):
                raise ValueError("Non-finite Terminal-Bench verifier reward")
            rewards.append(value)
    return {"n": len(trials), "n_errors": errors, "success_count": sum(r >= 1 for r in rewards),
            "accuracy": sum(r >= 1 for r in rewards) / len(trials),
            "mean_reward": sum(rewards) / len(trials)}


def run_terminal_bench(generate, b, out, base_seed, resume=False):
    options = b["suites"]["terminal_bench"]
    cached = Path(out) / "terminal_bench-results.json"
    if cached.exists():
        return read_json(cached)
    job_dir = Path(out) / "terminal-jobs/terminal-bench"
    with terminal_model_api(generate, options, out, base_seed) as api_base:
        config = terminal_job_config(options, api_base, out, b["max_context"])
        path = Path(out) / "harbor-config.json"
        if path.exists() and read_json(path) != config:
            raise ValueError("Terminal-Bench endpoint or harness config changed; cannot resume this job")
        atomic_json(path, config)
        if job_dir.exists():
            if not resume:
                raise ValueError("Terminal-Bench job exists; use --resume")
            command = options["command"] + ["jobs", "resume", "--job-path", str(job_dir.resolve())]
        else:
            command = options["command"] + ["run", "--config", str(path.resolve())]
        env = dict(os.environ, OPENAI_API_KEY="local-only")
        process = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            if process.wait() != 0:
                raise RuntimeError("Harbor failed; its job logs are retained for inspection and resume")
        finally:
            if process.poll() is None:
                generate.cancel.set()
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
        result = terminal_summary(job_dir, options["expected_tasks"] * options["n"])
        if (job_dir / "result.json").exists():
            atomic_json(Path(out) / "harbor-results.json", read_json(job_dir / "result.json"))
        atomic_json(cached, result)
        return result


def main():
    p = parser(__doc__)
    p.add_argument("--benchmark-config")
    p.add_argument("--no-cache", action="store_true", help="Recompute the whole prefix during generation")
    p.add_argument("--stage", choices=("pre", "post"), default="post")
    p.add_argument("--checkpoint")
    p.add_argument("--out")
    p.add_argument("--ifeval", action="store_true", help="Enable optional IFEval")
    p.add_argument("--gsm8k", action="store_true", help="Enable optional GSM8K")
    p.add_argument("--terminal-bench", action="store_true", help="Enable optional Terminal-Bench/Harbor")
    p.add_argument("--resume", action="store_true", help="Reuse completed samples under the identical protocol")
    p.add_argument("--freeze-only", action="store_true", help="Freeze cases and validate budgets without GPU generation")
    p.add_argument("--summary-only", action="store_true", help="Summarize existing samples without GPU generation")
    a = p.parse_args()
    if a.stage == "pre" and a.checkpoint:
        p.error("--checkpoint applies only to post evaluation")
    c = load_config(a.config)
    c["benchmark"] = b = benchmark_settings(c, a.benchmark_config, a.gsm8k, a.terminal_bench, ifeval=a.ifeval)
    if a.no_cache:
        b["use_cache"] = False
    prep, prepared = prepared_manifest(c)
    root = Path(a.out or c["output_dir"] + "-benchmark-v3")
    root.mkdir(parents=True, exist_ok=True)
    contract = {
        "protocol_version": b["protocol_version"], "prepared_manifest": prepared, "benchmark": b,
        "versions": versions(), "dtype": "float16", "use_cache": b["use_cache"], "do_sample": True,
        "attention": c["attn_implementation"],
        "seed": c["seed"], "seed_strategy": "sha256(base_seed,suite,case_index,sample_index)[:8]",
    }
    frozen_path = root / "frozen.json"
    if frozen_path.exists():
        frozen = read_json(frozen_path)
        if frozen["contract"] != contract:
            raise ValueError("Frozen protocol/environment differs; choose a fresh --out for the new protocol")
    else:
        if a.resume or a.summary_only:
            raise ValueError("No frozen benchmark exists at --out")
        frozen = {"contract": contract, **freeze_cases(c)}
        atomic_json(frozen_path, frozen)
    enabled = {suite for suite, options in b["suites"].items()
               if options["enabled"] and suite in DATASETS}
    if set(frozen["cases"]) != enabled:
        raise ValueError("Frozen benchmark suite selection differs")
    for suite in enabled:
        expected = DATASETS[suite][3]
        limit = b["suites"][suite].get("limit")
        if limit is not None:
            expected = min(limit, expected)
        if len(frozen["cases"][suite]) != expected:
            raise ValueError(f"Frozen {suite} case count differs: expected {expected}")
    out = root / a.stage
    if a.summary_only:
        if not out.is_dir():
            raise ValueError("No saved stage to summarize")
        results = {}
        for suite, cases in frozen["cases"].items():
            options = b["suites"][suite]
            rows = read_samples(out / f"{suite}.jsonl", cases, options["n"], c["seed"], suite)
            results[suite] = suite_summary(rows, cases, options["n"])
        atomic_json(out / "summary.json", {"contract": contract, "results": results})
        print(json.dumps(results, indent=2))
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(prep / "tokenizer", trust_remote_code=True)
    selection = validate_prompts(tok, frozen["cases"], b)
    atomic_json(root / "selection.json", selection)
    print("Benchmark selection:", json.dumps(selection), flush=True)
    if a.freeze_only:
        print("Frozen:", frozen_path, "(no GPU generation)")
        return
    if out.exists() and not a.resume:
        raise ValueError(f"{out} exists; use --resume or a fresh --out")
    if a.resume and not out.is_dir():
        raise ValueError("No interrupted stage exists to resume")
    out.mkdir(exist_ok=True)
    with stage_lock(out):
        checkpoint = a.checkpoint or c["output_dir"] + "/final"
        identity = checkpoint_identity(a.stage, checkpoint, c, prepared)
        run = {"contract": contract, "frozen_hash": digest(frozen), "checkpoint_identity": identity}
        if a.resume:
            if read_json(out / "run_config.json") != run:
                raise ValueError("Resume checkpoint or protocol changed")
        else:
            if (out / "run_config.json").exists():
                raise ValueError("Stage already initialized; use --resume")
            atomic_json(out / "run_config.json", run)
        if (out / "results.json").exists():
            print(json.dumps(read_json(out / "results.json")["results"], indent=2))
            return
        for suite, cases in frozen["cases"].items():
            read_samples(out / f"{suite}.jsonl", cases, b["suites"][suite]["n"],
                         c["seed"], suite, repair=True)
        if b["suites"]["terminal_bench"]["enabled"]:
            terminal_preflight(b["suites"]["terminal_bench"])
        ensure_scorers(out, c["seed"], ifeval=b["suites"]["ifeval"]["enabled"])
        gpu_check()
        model = load_model(a.stage, checkpoint, c, prep, prepared, tok)
        if b["max_context"] > getattr(model.config, "max_position_embeddings", b["max_context"]):
            raise ValueError("Configured context exceeds the model's context limit")
        if b["use_cache"]:
            from common.cache_probe import check_cache
            ids = tok.encode("Check cached decoding with a short prefix.", add_special_tokens=False)
            check_cache(model, ids)
        generate = LocalGenerator(model, tok, b["max_context"], use_cache=b["use_cache"])
        started = time.monotonic()
        state_path = out / "status.json"
        previous = read_json(state_path) if state_path.exists() else {}
        elapsed_before = previous.get("runtime_seconds", 0.0)

        def state(phase, **details):
            atomic_json(state_path, {"state": phase, "pid": os.getpid(), "updated_unix": time.time(),
                                    "runtime_seconds": elapsed_before + time.monotonic() - started, **details})

        def progress(suite, done, total):
            state("running", suite=suite, completed_samples=done, expected_samples=total)

        def interrupt(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        state("running")
        try:
            results = {}
            for suite, cases in frozen["cases"].items():
                results[suite] = run_suite(suite, cases, b["suites"][suite], out / f"{suite}.jsonl",
                                           generate, c["seed"], progress)
                atomic_json(out / f"{suite}-results.json", results[suite])
                print(suite, results[suite], flush=True)
            if b["heldout"]:
                cached = out / "heldout-results.json"
                results["heldout"] = read_json(cached) if cached.exists() else heldout_metrics(model, prep)
                atomic_json(cached, results["heldout"])
            if b["suites"]["terminal_bench"]["enabled"]:
                state("running", suite="terminal_bench")
                results["terminal_bench"] = run_terminal_bench(generate, b, out, c["seed"], a.resume)
            atomic_json(out / "results.json", {
                "checkpoint": checkpoint if a.stage == "post" else c["model"] + "@" + prepared["model_sha"],
                "checkpoint_identity": identity, "frozen_hash": digest(frozen), "contract": contract,
                "results": results, "runtime_seconds": elapsed_before + time.monotonic() - started,
            })
            state("complete")
            print("Saved:", out / "results.json", flush=True)
        except KeyboardInterrupt:
            generate.cancel.set()
            state("stopped")
            raise SystemExit(130)
        except BaseException as error:
            generate.cancel.set()
            state("failed", error=repr(error))
            raise


if __name__ == "__main__":
    main()
