#!/usr/bin/env python3
"""Fixed-budget, loopback-only vLLM experiment. Run in the pinned vLLM venv."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import math
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

VERSION = "0.33.0"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
ALIAS = "benchmark-model"
VARIANTS = {
    "default": [],
    "off": ["-cc", '{"cudagraph_mode":"NONE"}'],
    "restricted": ["-cc", '{"cudagraph_capture_sizes":[1,2,4,8,16]}'],
    "eager": ["--enforce-eager"],
}
CAPACITY = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")
GRAPH = re.compile(r"Graph capturing finished in ([\d.]+) secs, took ([\d.]+) GiB")
KV_BUDGET = re.compile(r"Available KV cache memory:\s*([\d.]+) GiB")
SLO = {"ttft_ms": 2000, "tpot_ms": 100}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def cli(*args):
    return [sys.executable, "-m", "vllm.entrypoints.cli.main", *args]


def read_url(base, suffix, timeout=3):
    with urllib.request.urlopen(base + suffix, timeout=timeout) as response:
        return response.read().decode()


def make_prompt(seed, index, length):
    rng = random.Random(seed * 1_000_003 + index)
    return [rng.randrange(1000, 20000) for _ in range(length)]


def completion(base, seed, index, length, output):
    body = {
        "model": ALIAS, "prompt": make_prompt(seed, index, length),
        "max_tokens": output, "temperature": 0, "ignore_eos": True,
        "add_special_tokens": False, "stream": True, "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base + "/v1/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    started = time.monotonic()
    batches, usage, done = [], None, False
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                msg = json.loads(data)
                if "error" in msg:
                    raise ValueError(str(msg["error"]))
                if msg.get("usage"):
                    usage = msg["usage"]
                for choice in msg.get("choices", []):
                    if ids := choice.get("token_ids"):
                        batches.append(((time.monotonic() - started) * 1000, len(ids)))
        if not (done and usage and batches and usage["prompt_tokens"] == length
                and usage["completion_tokens"] == output
                and sum(n for _, n in batches) == output):
            raise ValueError(f"invalid completion: done={done}, usage={usage}, "
                             f"streamed={sum(n for _, n in batches)}")
        times = [ms for ms, _ in batches]
        return {
            "index": index, "input_tokens": length, "output_tokens": output,
            "ttft_ms": times[0], "e2e_ms": (time.monotonic() - started) * 1000,
            "tpot_ms": (times[-1] - times[0]) / (output - 1),
            "itl_ms": [b - a for (a, an), (b, bn) in zip(batches, batches[1:])
                       if an == bn == 1],
            "multi_token_chunks": sum(n > 1 for _, n in batches),
        }
    except Exception as exc:
        return {"index": index, "error": repr(exc)}


def read_metric(text, name, reducer):
    pattern = rf"^{re.escape(name)}(?:\{{[^\n]*\}})?[ \t]+(\S+)"
    values = [float(m) for m in re.findall(pattern, text, re.M)]
    valid = [v for v in values if math.isfinite(v)]
    return reducer(valid) if valid else None


def gpu_query():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,memory.used",
         "--format=csv,noheader,nounits"], text=True, timeout=5,
    ).strip()


def load(base, folder, label, shape, seed):
    directory = folder / label
    directory.mkdir()
    length, output, concurrency, count = shape
    dump(directory / "workload.json", dict(prompt=length, output=output,
         concurrency=concurrency, requests=count, seed=seed))
    snapshots = []
    stop = threading.Event()
    origin = time.monotonic()

    def sample(label):
        elapsed = time.monotonic() - origin
        try:
            raw = read_url(base, "/metrics")
        except Exception as exc:
            raw = ""
            (directory / f"{label}.error.txt").write_text(repr(exc))
        (directory / f"{label}.prom").write_text(raw)
        try:
            gpu = gpu_query()
            temp, clock, mib = (int(x.strip()) for x in gpu.split(","))
        except (ValueError, OSError, subprocess.SubprocessError):
            temp = clock = mib = None
        snapshots.append({
            "name": label, "elapsed_s": elapsed, "gpu_mib": mib,
            "temperature_c": temp, "sm_clock_mhz": clock,
            "kv_usage": read_metric(raw, "vllm:kv_cache_usage_perc", max),
            "preemptions": read_metric(raw, "vllm:num_preemptions_total", sum),
        })

    def observe():
        index = 0
        while not stop.is_set():
            sample(f"sample-{index:04d}")
            index += 1
            stop.wait(1)

    sample("before")
    sampler = threading.Thread(target=observe)
    sampler.start()
    started = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            requests = list(pool.map(
                lambda i: completion(base, seed, i, length, output), range(count)
            ))
        elapsed = time.monotonic() - started
    finally:
        stop.set()
        sampler.join()
    sample("after")
    dump(directory / "raw.json", dict(elapsed_s=elapsed, requests=requests,
                                       snapshots=snapshots))
    if any("error" in row for row in requests):
        raise RuntimeError(f"one or more invalid completions: {directory / 'raw.json'}")


def ready(base, process, limit):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with status {process.returncode}")
        try:
            if ALIAS in [x["id"] for x in json.loads(read_url(base, "/v1/models"))["data"]]:
                return
        except (OSError, ValueError, KeyError):
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    raise TimeoutError(f"vLLM did not become ready within {limit}s")


def finish(process):
    # This group contains only the server and workers launched by this harness.
    try:
        import os
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def server(base, port, gpu_budget, folder, variant, startup_timeout, extended):
    import os
    folder.mkdir()
    log = folder / "server.log"
    command = cli("serve", MODEL, "--revision", REV, "--tokenizer-revision", REV,
                  "--served-model-name", ALIAS, "--host", "127.0.0.1", "--port", str(port),
                  "--dtype", "float16", "--attention-backend", "TRITON_ATTN",
                  "--generation-config", "vllm",
                  "--max-model-len", "4096", "--max-num-seqs", "64",
                  "--max-num-batched-tokens", "2048", "--no-enable-prefix-caching",
                  "--gpu-memory-utilization", str(gpu_budget), "--seed", "2027",
                  *VARIANTS[variant])
    env = os.environ | {
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1", "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_CACHE_ROOT": str(folder.resolve() / "compile-cache"),
        "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1",
    }
    dump(folder / "command.json", {"argv": command, "overrides": {
        k: v for k, v in env.items() if k in ("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS",
        "VLLM_USE_V2_MODEL_RUNNER", "VLLM_CACHE_ROOT", "VLLM_NO_USAGE_STATS", "HF_HUB_OFFLINE")}})
    status = {"variant": variant, "state": "failed"}
    with log.open("w") as stream:
        started = time.monotonic()
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        try:
            ready(base, process, startup_timeout)
            status["startup_s"] = time.monotonic() - started
            text = log.read_text(errors="replace")
            cap, graph, budget = CAPACITY.findall(text), GRAPH.findall(text), KV_BUDGET.findall(text)
            status["kv_tokens"] = int(cap[-1].replace(",", "")) if cap else None
            status["kv_budget_gib"] = float(budget[-1]) if budget else None
            status["graph_capture_gib"] = float(graph[-1][1]) if graph else None
            status["graph_capture_s"] = float(graph[-1][0]) if graph else None
            if not cap or (variant not in ("off", "eager") and not graph):
                raise RuntimeError("startup logs do not confirm required capacity/capture")
            if variant in ("off", "eager") and graph:
                raise RuntimeError("unexpected graph capture in graphs-off/eager configuration")
            status["idle_gpu_sample"] = gpu_query()
            warm = completion(base, 13, 0, 256, 16)
            dump(folder / "warmup.json", warm)
            if "error" in warm:
                raise RuntimeError(f"warmup failed: {warm['error']}")
            load(base, folder, "short_c1", (256, 64, 1, 12), 2027)
            # Long-shape/high-concurrency warm-up is not included in measured workloads.
            load(base, folder, "warm_long_c48", (3968, 128, 48, 48), 13)
            load(base, folder, "long_c48", (3968, 128, 48, 96), 2027)
            if extended:
                load(base, folder, "long_c24", (3968, 128, 24, 72), 2027)
                load(base, folder, "long_c64", (3968, 128, 64, 128), 2027)
            status["state"] = "complete"
        except (OSError, RuntimeError, ValueError) as exc:
            status["error"] = repr(exc)
            print(f"{folder.name}: {exc}; see {log}", flush=True)
        finally:
            finish(process)
            dump(folder / "status.json", status)
    return status["state"] == "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--gpu-budget", type=float, default=0.48)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--startup-timeout", type=int, default=720)
    args = parser.parse_args()
    if sys.platform != "linux" or not shutil.which("nvidia-smi"):
        parser.exit(2, "Requires a Linux NVIDIA CUDA runtime (use the Colab notebook).\n")
    if not 0 < args.gpu_budget < 1:
        parser.error("gpu-budget must be between zero and one")
    if importlib.metadata.version("vllm") != VERSION:
        parser.error(f"requires vLLM {VERSION}")
    # Use a child so the preflight CUDA context does not consume the server budget.
    probe = json.loads(subprocess.check_output([sys.executable, "-c", """
import json, torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Requires one visible CUDA GPU")
cc = torch.cuda.get_device_capability()
if cc < (7, 5):
    raise SystemExit("Requires CUDA compute capability >= 7.5")
torch.add(torch.ones(1, device="cuda"), 1).cpu()
print(json.dumps({"torch": torch.__version__, "torch_cuda": torch.version.cuda,
    "compute_capability": cc,
    "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // 2**20}))
"""], text=True))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True))
    (args.out / "freeze.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True))
    variants = list(VARIANTS) if args.full else ["default", "off"]
    if args.reverse:
        variants.reverse()
    dump(args.out / "manifest.json", {
        "variants": variants, "python": sys.version, "vllm": VERSION, **probe,
        "model": MODEL, "revision": REV, "gpu_budget": args.gpu_budget,
        "slo_ms": SLO,
    })
    base = f"http://127.0.0.1:{args.port}"
    if subprocess.run([sys.executable, "-c",
        "import socket,sys; s=socket.socket(); s.bind(('127.0.0.1',int(sys.argv[1])))",
        str(args.port)], capture_output=True).returncode:
        parser.error(f"loopback port {args.port} is unavailable")
    checks = []
    for variant in variants:
        print(f"Starting {variant}; logs: {args.out / variant / 'server.log'}", flush=True)
        checks.append(server(base, args.port, args.gpu_budget, args.out / variant,
                             variant, args.startup_timeout, args.extended))
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
