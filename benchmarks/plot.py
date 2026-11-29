"""Generate the README figure directly from independently validated raw records."""
from collections import defaultdict
from pathlib import Path

from analyze import collect, ROOT

OFF, ON = "#355c88", "#a33d24"


def render(rows):
    panels = [
        ("KV capacity", "kv_tokens", ("short_c1",), 150_000, (0, 50_000, 100_000, 150_000), 1000, "thousand tokens"),
        ("Light-load decode", "median_tpot_ms", ("short_c1",), 30, (0, 10, 20, 30), 1, "median TPOT (ms)"),
        ("Throughput", "output_tok_s", ("long_c24", "long_c32", "long_c48"), 40, (0, 10, 20, 30, 40), 1, "output tokens/s"),
        ("Scheduler preemptions", "preemptions_per_100", ("long_c24", "long_c32", "long_c48"), 4, (0, 1, 2, 3, 4), 1, "events per 100 completions"),
        ("Tail latency", "p95_e2e_ms", ("long_c24", "long_c32", "long_c48"), 270_000, (0, 60_000, 120_000, 180_000, 240_000), 1000, "p95 end-to-end (s)"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="660" viewBox="0 0 1260 660" role="img" aria-labelledby="title desc">',
        '<title id="title">Less KV cache and more preemptions, without a demonstrated serving penalty</title>',
        '<desc id="desc">Five zero-based panels compare graphs disabled and default capture. Default improves light-load decode time and reduces capacity. At c32 and c48 it records 3.125 preemptions per 100 completions; neither throughput nor tail latency shows a material penalty.</desc>',
        '<rect width="1260" height="660" fill="#f8fafc"/>',
        '<g font-family="system-ui,sans-serif" fill="#172235">',
        '<text x="28" y="42" font-size="27" font-weight="700">Less KV cache, faster decode — no demonstrated serving penalty</text>',
        '<text x="28" y="71" font-size="16">Tesla T4  ·  vLLM 0.33.0  ·  Qwen2.5-1.5B-Instruct FP16  ·  48% configured GPU memory budget</text>',
    ]
    for i, (title, key, workloads, ymax, ticks, divisor, unit) in enumerate(panels):
        x, y = 28 + (i % 3) * 405, 100 + (i // 3) * 256
        svg += [f'<rect x="{x}" y="{y}" width="390" height="240" rx="10" fill="white" stroke="#d9e2ed"/>',
                f'<text x="{x+16}" y="{y+28}" font-size="18" font-weight="700">{title}</text>',
                f'<text x="{x+16}" y="{y+49}" font-size="13">{unit}</text>']
        baseline = y + 204
        for tick in ticks:
            h = baseline - 130 * tick / ymax
            svg += [f'<path d="M{x+53} {h:.2f}H{x+365}" stroke="#e0e7ef"/>',
                    f'<text x="{x+46}" y="{h+4:.2f}" text-anchor="end" font-size="11">{tick/divisor:g}</text>']
        for j, workload in enumerate(workloads):
            cx = x + 55 + 310 * (j + .5) / len(workloads)
            label = "c1" if workload == "short_c1" else workload.split("_")[1]
            svg.append(f'<text x="{cx:g}" y="{y+225}" text-anchor="middle" font-size="13">{label}</text>')
            grouped = defaultdict(list)
            selected = rows if key != "kv_tokens" else [
                r for r in rows if (r["run"], r["workload"]) in
                {("pilot", "short_c1"), ("screen", "long_c24"), ("reverse", "short_c1")}
            ]
            for row in selected:
                if row["workload"] == workload or key == "kv_tokens":
                    grouped[row["variant"]].append(row[key])
            for arm, color, shift in (("off", OFF, -18), ("default", ON, 18)):
                values = grouped[arm]
                for k, value in enumerate(values):
                    px = cx + shift + 8 * (k - (len(values) - 1) / 2)
                    py = baseline - 130 * value / ymax
                    svg.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.6" fill="{color}"><title>{value/divisor:.3f}</title></circle>')
    svg += [
        f'<circle cx="865" cy="399" r="5" fill="{OFF}"/><text x="879" y="404" font-size="15">Graphs off, compilation retained</text>',
        f'<circle cx="865" cy="428" r="5" fill="{ON}"/><text x="879" y="433" font-size="15">Default capture</text>',
        '<text x="860" y="469" font-size="14">Each dot is one measured run or startup.</text>',
        '<text x="860" y="491" font-size="14">Horizontal offsets separate repeated dots.</text>',
        '<text x="860" y="521" font-size="14">c = client concurrency cap, not GPU residency.</text>',
        '<text x="28" y="632" font-size="14">c1: 256 input / 64 output, 12 requests per arm. c24–48: 3,968 input / 128 output, 96 per arm. Points are not interpolated.</text>',
        '</g></svg>',
    ]
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    out = ROOT / "results/figures/summary.svg"
    out.write_text(render(collect()))
    print(out.relative_to(ROOT))
