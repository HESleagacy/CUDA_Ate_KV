#!/usr/bin/env python3
"""Validate workload artifacts and write a CSV and a figure without dependencies."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from xml.sax.saxutils import escape


def read_json(path):
    return json.loads(path.read_text())


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


def summarize(raw, workload, slo):
    rows, elapsed = raw["requests"], raw["elapsed_s"]
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid elapsed time")
    if sorted(r["index"] for r in rows) != list(range(workload["requests"])):
        raise ValueError("missing or duplicate request records")
    for r in rows:
        if ("error" in r or r["input_tokens"] != workload["prompt"]
                or r["output_tokens"] != workload["output"]):
            raise ValueError("one or more requests failed or changed shape")
        for value in (r["ttft_ms"], r["tpot_ms"], r["e2e_ms"], *r["itl_ms"]):
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid latency")
        if not r["ttft_ms"] <= r["e2e_ms"]:
            raise ValueError("TTFT exceeds end-to-end latency")
    ss = raw["snapshots"]
    before, after = [next(s["preemptions"] for s in ss if s["name"] == name)
                     for name in ("before", "after")]
    if before is not None and after is not None and after < before:
        raise ValueError("preemption counter reset during workload")
    active = [s for s in ss if s["name"].startswith("sample-")]
    kv = [s["kv_usage"] for s in active if s["kv_usage"] is not None]
    mib = [s["gpu_mib"] for s in active if s["gpu_mib"] is not None]
    goodput = sum(all(r[k] <= v for k, v in slo.items()) for r in rows) / elapsed
    return {
        "client_concurrency_cap": workload["concurrency"], "completed": len(rows),
        "elapsed_s": elapsed, "req_s": len(rows) / elapsed,
        "output_tok_s": sum(r["output_tokens"] for r in rows) / elapsed,
        "total_tok_s": sum(r["input_tokens"] + r["output_tokens"] for r in rows) / elapsed,
        "illustrative_goodput_req_s": goodput,
        "median_ttft_ms": statistics.median(r["ttft_ms"] for r in rows),
        "p95_ttft_ms": p95([r["ttft_ms"] for r in rows]),
        "p95_tpot_ms": p95([r["tpot_ms"] for r in rows]),
        "p95_itl_ms": p95([v for r in rows for v in r["itl_ms"]]),
        "p95_e2e_ms": p95([r["e2e_ms"] for r in rows]),
        "multi_token_chunks": sum(r["multi_token_chunks"] for r in rows),
        "peak_sampled_gpu_mib": max(mib, default=None),
        "peak_sampled_kv_fraction": max(kv, default=None),
        "preemptions": after - before if before is not None and after is not None else None,
    }


def figure(rows, path):
    selected = [r for r in rows if r["workload"] == "long_c48"]
    if len({r["variant"] for r in selected}) < 2:
        return False
    charts = [("KV cache capacity (tokens)", "kv_tokens"),
              ("Long workload output tokens/s", "output_tok_s"),
              ("Long workload p95 TTFT (ms)", "p95_ttft_ms")]
    height = 123 + len(charts) * (43 + 30 * len(selected))
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 {height}">',
        f'<rect width="850" height="{height}" fill="#f8fafc"/>',
        '<g fill="#0f172a" font-family="system-ui,sans-serif">',
        '<text x="28" y="39" font-size="25" font-weight="700">vLLM: capacity and performance under load</text>',
        '<text x="28" y="66" font-size="14">One GPU, fixed budget, client concurrency cap 48; single run per variant.</text>',
    ]
    y = 100
    for label, key in charts:
        maximum = max(r[key] for r in selected) or 1
        svg.append(f'<text x="28" y="{y}" font-size="17" font-weight="700">{escape(label)}</text>')
        for row in selected:
            y += 30
            val = row[key]
            width = 530 * val / maximum
            svg.extend([
                f'<text x="28" y="{y}" font-size="13">{escape(row["variant"])}</text>',
                f'<rect x="135" y="{y-14}" width="{width:.2f}" height="18" fill="#0f766e"/>',
                f'<text x="{145+width:.2f}" y="{y}" font-size="13">{val:,.2f}</text>',
            ])
        y += 43
    path.write_text("\n".join([*svg, "</g></svg>"]) + "\n")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    manifest = read_json(args.run / "manifest.json")
    long_labels = {"long_c24", "long_c48", "long_c64"}
    results, errors = [], []
    for name in manifest["variants"]:
        folder = args.run / name
        try:
            status = read_json(folder / "status.json")
            if status["state"] != "complete":
                errors.append(f"{name}: {status.get('error', 'run incomplete')}")
                continue
            for work in sorted(folder.iterdir()):
                if work.name != "short_c1" and work.name not in long_labels:
                    continue
                workload = read_json(work / "workload.json")
                summary = summarize(read_json(work / "raw.json"), workload, manifest["slo_ms"])
                results.append({"variant": name, "workload": work.name, **{
                    k: status[k] for k in ("startup_s", "kv_tokens", "kv_budget_gib",
                    "graph_capture_gib", "graph_capture_s")}, **summary})
            if not {"short_c1", "long_c48"}.issubset(
                r["workload"] for r in results if r["variant"] == name
            ):
                errors.append(f"{name}: missing required workload")
        except (ValueError, OSError, KeyError, StopIteration) as exc:
            errors.append(f"{name}: {exc}")
    (args.run / "validation.txt").write_text(
        "\n".join(errors or ["Artifact checks passed; findings still require interpretation."]) + "\n"
    )
    if results:
        with (args.run / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        if not errors:
            figure(results, args.run / "comparison.svg")
    print((args.run / "validation.txt").read_text(), end="")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
