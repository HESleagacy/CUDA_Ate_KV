"""Recompute measured tables from the archived request and sampler records."""
import csv
import json
from pathlib import Path
from statistics import median

from report import summarize

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("off", "default")
RUNS = {
    "pilot": ("short_c1", "long_c48"),
    "screen": ("long_c24", "long_c32"),
    "reverse": ("short_c1", "long_c24", "long_c32"),
}


def load(path):
    return json.loads(path.read_text())


def collect(root=ROOT):
    rows = []
    for run, labels in RUNS.items():
        directory = root / "results/raw" / run
        manifest = load(directory / "manifest.json")
        assert manifest["gpu_budget"] == 0.48 and manifest["vllm"] == "0.33.0"
        assert manifest["variants"] == (list(ARMS) if run == "reverse" else list(reversed(ARMS)))
        configs = [load(directory / arm / "config.json") for arm in ("default", "off")]
        assert configs[1]["args"][:-2] == configs[0]["args"]
        assert json.loads(configs[1]["args"][-1]) == {"cudagraph_mode": "NONE"}
        assert configs[1]["environment"] == configs[0]["environment"]
        for label in labels:
            workload = load(directory / "off" / label / "workload.json")
            expected = ((256, 64, 1, 12, 2027) if label == "short_c1" else
                        (3968, 128, int(label.split("_c")[-1]), 96, 2027))
            assert workload == dict(zip(("prompt", "output", "concurrency", "requests", "seed"), expected))
            for arm in ARMS:
                folder = directory / arm
                status = load(folder / "status.json")
                assert status["state"] == "complete"
                assert (status["graph_capture_gib"] is None) == (arm == "off")
                work = folder / label
                assert workload == load(work / "workload.json")
                raw = load(work / "raw.json")
                result = summarize(raw, workload, manifest["slo_ms"])
                events = result["preemptions"]
                assert events is not None
                rows.append(dict(run=run, workload=label, variant=arm,
                                 kv_tokens=status["kv_tokens"],
                                 kv_budget_gib=status["kv_budget_gib"],
                                 graph_capture_gib=status["graph_capture_gib"],
                                 startup_s=status["startup_s"],
                                 median_tpot_ms=median(r["tpot_ms"] for r in raw["requests"]),
                                 preemptions_per_100=100 * events / result["completed"], **result))
    return rows


def encode(rows):
    from io import StringIO
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def main():
    rows = collect()
    dest = ROOT / "results/processed"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "metrics.csv").write_text(encode(rows))
    comparisons = []
    for off, default in zip(rows[::2], rows[1::2]):
        def pct(key):
            return 100 * (default[key] / off[key] - 1)
        comparisons.append(dict(run=off["run"], workload=off["workload"],
                                kv_pct=pct("kv_tokens"), median_tpot_pct=pct("median_tpot_ms"),
                                output_throughput_pct=pct("output_tok_s"), p95_e2e_pct=pct("p95_e2e_ms"),
                                preemptions_off=off["preemptions"],
                                preemptions_default=default["preemptions"],
                                completed_per_arm=off["completed"]))
    (dest / "paired-deltas.csv").write_text(encode(comparisons))
    print(f"Regenerated {len(rows)} workload rows and {len(comparisons)} paired comparisons.")


if __name__ == "__main__":
    main()
