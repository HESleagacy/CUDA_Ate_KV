"""Fresh Colab launcher for the same-shape 32/24 crossover screen."""
import csv
import hashlib
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import traceback


PILOT_HASH = "a0bc21538ee197453b54ae2f12a9ed21e6ada6160d0f24fb573173b30741f521"
AUDIO_SHA = "e9c07cfdab691454092ff12d21dd1407a4bb8ad081d38f222cf6fcf6abcc18c8"
AUDIO = ("https://download-r2.pytorch.org/whl/cu130/"
         "torchaudio-2.11.0%2Bcu130-cp313-cp313-manylinux_2_28_x86_64.whl"
         f"#sha256={AUDIO_SHA}")
ORDER = (32, 24)
ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv/bin/python"
RUN = ROOT / "run"


def call(*args):
    subprocess.run([str(x) for x in args], cwd=ROOT, check=True)


def make_runner(original):
    if hashlib.sha256(original).hexdigest() != PILOT_HASH:
        raise ValueError("The original pilot runner failed its fingerprint check.")
    source = original.decode()
    start = '            load(base, folder, "short_c1", (256, 64, 1, 12), 2027)'
    end = '            status["state"] = "complete"'
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError("Original workload block not found.")
    lo = source.index(start)
    hi = source.index(end, lo)
    replacement = f"""            for concurrency in {ORDER!r}:
                load(base, folder, f"warm_long_c{{concurrency}}",
                     (3968, 128, concurrency, concurrency), 13)
                load(base, folder, f"long_c{{concurrency}}",
                     (3968, 128, concurrency, 96), 2027)
"""
    return source[:lo] + replacement + source[hi:]


def setup():
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError(f"Retry 03 used Python 3.13; this runtime has {sys.version.split()[0]}.")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if not re.fullmatch(r"[^,\n]*T4[^,\n]*,\s*\d+\s*", gpu):
        raise RuntimeError(f"Expected one T4: {gpu}")
    if min(0.48, 7424 / int(gpu.rsplit(",", 1)[1])) != 0.48:
        raise RuntimeError(f"GPU differs from Retry 03 budget: {gpu}")
    call(sys.executable, "-m", "pip", "install", "uv==0.9.28")
    call(sys.executable, "-m", "uv", "venv", "--seed", "--python", sys.executable,
         ROOT / ".venv")
    requirements = ROOT / "requirements.txt"
    if not requirements.is_file():
        requirements = ROOT.parent / "requirements.txt"
    call(PY, "-m", "pip", "install", "-r", requirements, AUDIO,
         "--extra-index-url", "https://download.pytorch.org/whl/cu130")
    call(PY, "-c", """
import os, torch, torchaudio, vllm, vllm._C_stable_libtorch
from vllm import EngineArgs
assert vllm.__version__ == '0.33.0', vllm.__version__
assert torch.__version__ == '2.14.0+cu130', torch.__version__
assert torchaudio.__version__ == '2.11.0+cu130', torchaudio.__version__
assert torch.cuda.get_device_capability() == (7, 5)
torch.add(torch.ones(1, device='cuda'), 1).cpu()
print('Verified:', vllm.__version__, torch.__version__, torchaudio.__version__)
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
from huggingface_hub import snapshot_download
from bench import MODEL, REV
print(snapshot_download(MODEL, revision=REV,
    allow_patterns=['*.json', '*.txt', '*.safetensors', '*.jinja']))
""")


def analyze():
    summarize = runpy.run_path(str(ROOT / "report.py"))["summarize"]
    manifest = json.loads((RUN / "manifest.json").read_text())
    rows, errors = [], []
    for variant in ("default", "off"):
        folder = RUN / variant
        for c in ORDER:
            label = f"long_c{c}"
            try:
                status = json.loads((folder / "status.json").read_text())
                workload = json.loads((folder / label / "workload.json").read_text())
                assert workload == dict(prompt=3968, output=128, concurrency=c,
                                        requests=96, seed=2027), workload
                raw = json.loads((folder / label / "raw.json").read_text())
                rows.append(dict(variant=variant, workload=label, kv_tokens=status["kv_tokens"],
                                 server_state=status["state"],
                                 **summarize(raw, workload, manifest["slo_ms"])))
            except (AssertionError, OSError, ValueError, KeyError, StopIteration) as exc:
                errors.append(f"{variant}/{label}: {exc!r}")
    if rows:
        with (ROOT / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(f"{row['variant']:7} {row['workload']:8} {row['output_tok_s']:.2f} output tok/s"
                  f" | p95 E2E {row['p95_e2e_ms']/1000:.2f}s | preemptions {row['preemptions']}")
    message = "\n".join(errors) if errors else "4/4 workload records checked; interpretation pending."
    (ROOT / "validation.txt").write_text(message + "\n")
    print(message)
    return int(bool(errors))


def main():
    runner = ROOT / "bench_followup.py"
    source = make_runner((ROOT / "bench.py").read_bytes())
    compile(source, str(runner), "exec")
    runner.write_text(source)
    (ROOT / "provenance.json").write_text(json.dumps({
        "pilot_sha256": PILOT_HASH,
        "followup_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "workload_order": ORDER, "variant_order": ["default", "off"],
        "gpu_budget": 0.48, "torch_audio_wheel": AUDIO,
    }, indent=2) + "\n")
    setup()
    result = subprocess.run([str(PY), str(runner), "--out", str(RUN), "--gpu-budget", "0.48"],
                            cwd=ROOT)
    summary = analyze() if (RUN / "manifest.json").exists() else 1
    return result.returncode or summary


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
