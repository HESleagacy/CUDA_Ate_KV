"""Approved T4 confirmation and headroom comparison; reuses the Milestone 02 setup."""
import csv
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

import milestone

ROOT = Path(__file__).resolve().parent
BLOCKS = (
    ("repeat-48", "0.48", True, (
        ("short_c1", (256, 64, 1, 12)),
        ("long_c24", (3968, 128, 24, 96)),
        ("long_c32", (3968, 128, 32, 96)),
    )),
    ("headroom-55", "0.55", False, (
        ("long_c32", (3968, 128, 32, 96)),
    )),
)


def runner_text(original, workloads):
    # This verifies the original fingerprint and identifies the workload block.
    source = milestone.make_runner(original)
    start = f"            for concurrency in {milestone.ORDER!r}:\n"
    lo = source.index(start)
    hi = source.index('            status["state"] = "complete"', lo)
    lines = []
    for label, shape in workloads:
        if label.startswith("long_"):
            warm = (*shape[:3], shape[2])
            lines.append(f"            load(base, folder, {'warm_' + label!r}, {warm!r}, 13)\n")
        lines.append(f"            load(base, folder, {label!r}, {shape!r}, 2027)\n")
    return source[:lo] + "".join(lines) + source[hi:]


def record_summary(run, block, budget, workloads):
    summarize = runpy.run_path(str(ROOT / "report.py"))["summarize"]
    read = lambda p: json.loads(p.read_text())
    manifest = read(run / "manifest.json")
    if manifest["gpu_budget"] != float(budget):
        raise ValueError("Unexpected GPU budget")
    rows, errors = [], []
    for variant in manifest["variants"]:
        server = run / variant
        for label, shape in workloads:
            try:
                status = read(server / "status.json")
                w = read(server / label / "workload.json")
                if w != dict(zip(("prompt", "output", "concurrency", "requests", "seed"),
                                 (*shape, 2027))):
                    raise ValueError(f"Unexpected workload: {w}")
                raw = read(server / label / "raw.json")
                values = summarize(raw, w, manifest["slo_ms"])
                events = values["preemptions"]
                rows.append(dict(block=block, budget=budget, variant=variant, workload=label,
                                 server_state=status["state"], kv_tokens=status["kv_tokens"],
                                 kv_budget_gib=status["kv_budget_gib"],
                                 graph_capture_gib=status["graph_capture_gib"],
                                 startup_s=status["startup_s"],
                                 preemptions_per_100=(None if events is None else
                                                       100 * events / values["completed"]),
                                 **values))
            except (ValueError, OSError, KeyError, StopIteration) as exc:
                errors.append(f"{variant}/{label}: {exc!r}")
    return rows, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", action="store_true", help="also attempt the unmeasured 55% control")
    args = parser.parse_args()
    blocks = BLOCKS if args.headroom else BLOCKS[:1]
    metadata, rows, errors = [], [], []
    original = (ROOT / "bench.py").read_bytes()
    for port, (name, budget, reverse, workloads) in enumerate(blocks, 8765):
        runner = ROOT / f"{name}.py"
        text = runner_text(original, workloads)
        compile(text, str(runner), "exec")
        runner.write_text(text)
        command = [str(milestone.PY), str(runner), "--out", str(ROOT / name),
                   "--gpu-budget", budget, "--port", str(port),
                   *(["--reverse"] if reverse else [])]
        metadata.append(dict(block=name, command=command, workloads=workloads,
                             variant_order=["off", "default"] if reverse else ["default", "off"],
                             runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest()))
    (ROOT / "provenance.json").write_text(json.dumps({
        "pilot_sha256": milestone.PILOT_HASH, "blocks": metadata,
        "torchaudio_wheel": milestone.AUDIO,
    }, indent=2) + "\n")
    milestone.setup()
    for (name, budget, _, workloads), m in zip(blocks, metadata):
        print(f"\n=== {name} ===", flush=True)
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,memory.free",
             "--format=csv,nounits"], text=True)
        (ROOT / f"{name}-gpu-before.csv").write_text(gpu)
        result = subprocess.run(m["command"], cwd=ROOT)
        if result.returncode:
            errors.append(f"{name}: benchmark exited {result.returncode}")
        try:
            part, issues = record_summary(ROOT / name, name, budget, workloads)
            rows.extend(part)
            errors.extend(f"{name}/{issue}" for issue in issues)
        except (ValueError, OSError, KeyError) as exc:
            errors.append(f"{name}: {exc!r}")
        if rows:
            with (ROOT / "summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        if errors:
            # Keep partial data and don't spend more GPU time on a broken setup.
            break
    message = "\n".join(errors) if errors else f"{len(rows)} workload records checked; interpretation pending."
    (ROOT / "validation.txt").write_text(message + "\n")
    print(message, flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
