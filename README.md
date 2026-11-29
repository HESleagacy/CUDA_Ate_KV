# CUDA Graphs Ate My KV Cache: The Hidden Trade-off Between GPU Acceleration and LLM Serving Capacity

CUDA Graphs reduce CPU launch overhead, but capture can use GPU memory that an inference server would otherwise budget for the KV cache. We measured the resulting trade-off in vLLM on one NVIDIA Tesla T4 at a fixed, deliberately constrained memory budget.

## TL;DR

**Faster decoding, less KV cache.** Default capture left **5.4% fewer KV cache slots** and lowered light-load median time per output token from **26.12 to 16.17 ms** in the reverse-order run. At a client concurrency cap of 32, default capture recorded **three preemptions per 96 completions** versus zero with graphs disabled, in both run orders. At concurrency 24, neither mode preempted. At concurrency 32 the throughput gap was under 3% in both runs, and p95 end-to-end latency was slightly lower with graphs. **Cache capacity, scheduler pressure, and user-visible performance are different signals.**

![Five directly measured comparisons: KV capacity, light-load decode time, output throughput, preemption rate and p95 end-to-end latency](results/figures/summary.svg)

## Reverse-order run

| Metric | Graphs off, compilation retained | Default capture |
|---|---:|---:|
| KV cache capacity | 131,680 tokens | 124,512 tokens |
| c1 median time per output token | 26.12 ms | 16.17 ms |
| c24 generated throughput | 36.41 tokens/s | 36.33 tokens/s |
| c32 generated throughput | 36.63 tokens/s | 35.62 tokens/s |
| c32 preemptions per 96 completions | 0 | 3 |
| c32 p95 end-to-end latency | 190.46 s | 188.23 s |

The [processed results](results/processed/metrics.csv) include the pilot, original c24/c32 screen, and reverse-order run. At c32, default-capture throughput was 1.88% lower in the original screen and 2.76% lower in the repeat. Both differences were below our predefined 5% practical threshold. This is **not** statistical equivalence and does not establish a crossover or a case for disabling graphs.

## Setup and reproduction

One T4 per session; Qwen2.5-1.5B-Instruct at commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; vLLM 0.33.0; Python 3.13; FP16; Triton attention; CUDA 13.0 PyTorch. The server's memory utilization setting was 0.48. Short workload: 256 input/64 output tokens, c1. Long workload: 3,968 input/128 output tokens, at c24, c32 or c48. The c24/c32 pair was repeated with both mode and workload order reversed. See [methodology](docs/methodology.md) for backend, dependency, and workload details.

**Regenerate tables and figure without a GPU**, from this directory:

```sh
python3 benchmarks/analyze.py
python3 benchmarks/plot.py
python3 -m unittest discover -s tests -v
```

**Rerun the reverse-order benchmark:** upload [the self-contained notebook](notebooks/reproduce.ipynb) to Google Colab, select one **T4 GPU**, and run its single code cell. It sets up an isolated environment, fetches the pinned model, and packages raw output and logs. Budget roughly 30–35 minutes after setup; availability and runtime limits vary. If the browser does not download the archive automatically, use Colab’s Files pane.

On a compatible Linux T4 host with Python 3.13, a CUDA-13-compatible NVIDIA driver and Internet access, the same launcher can be run in a scratch directory:

```sh
scratch=$(mktemp -d)
cp benchmarks/{bench,report,milestone,confirm}.py requirements.txt "$scratch/"
python3 "$scratch/confirm.py"
```

## Scope and limitations

The model, GPU type, memory setting, and synthetic closed-loop traffic are specific to this experiment. Capacity and c32 preemption behavior repeated, but there were only two fixed-shape comparison blocks at c24/c32, and c48 ran once. We did not measure recomputation cost or establish production SLOs. See [findings and limitations](docs/findings.md).

## References, citation, and license

See [technical references](docs/references.md) for the pinned vLLM memory and scheduler paths, related experiments, and prior work. Cite this artifact and the revision used; [CITATION.cff](CITATION.cff) gives a handle rather than an invented name or affiliation. Project code and documentation use the [MIT license](LICENSE); referenced engines and downloaded model weights are third-party and are not redistributed here.
