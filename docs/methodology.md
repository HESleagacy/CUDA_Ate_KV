# Methodology

**Question:** can the memory cost of default CUDA Graph capture change scheduler behavior or serving performance under a fixed GPU budget?

| Setting | Value |
|---|---|
| GPU/runtime | One Tesla T4 per Colab session, driver 580.82.07 for confirmation, capability 7.5; 15,360 MiB reported by NVML, 14,912 MiB reported by PyTorch |
| Environment | Python 3.13, CUDA 13.0 PyTorch 2.14.0, TorchAudio 2.11.0, vLLM 0.33.0. Resolved package lists are saved with each run. The two c24/c32 blocks have identical freeze lists; the earlier pilot differed in some CUDA build tags. |
| Model | Qwen2.5-1.5B-Instruct, `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; FP16 weights and cache, Triton attention, no speculative decoding, no prefix caching |
| Resource controls | `gpu_memory_utilization=0.48` (a vLLM target, not a measured allocation cap), 4,096 maximum context, 64 scheduler sequences, 2,048 scheduler tokens per step; graph memory estimation explicitly enabled, V1 model runner |
| Treatments | Default graph policy versus `cudagraph_mode=NONE`; `VLLM_COMPILE` remained active in both. This is a deployment-policy comparison; graph modes may affect dispatch and padding, not just launch overhead. |
| Traffic | Deterministic synthetic token IDs, measured seed 2027, greedy decoding, EOS ignored, exact input/output lengths checked. A controller starts another request when a previous one finishes. Client concurrency cap is not GPU residency. |

## Blocks and measurement

- `pilot`: default first; c1 (256/64 input/output, 12 requests per mode) then c48 (3,968/128, 96 per mode).
- `screen`: default first; c32 then c24, both at 3,968/128 and 96 requests per mode.
- `reverse`: graphs-off first; c1 then c24 then c32 with the same measured shapes and counts.
- Each startup used a separate vLLM compilation cache. Each long workload had a separate warm-up with seed 13 and one request per worker. Warm-up records are retained but excluded. The short check followed an initial single-request warm-up.
- Output throughput divides verified generated tokens by workload wall time, including ramp and drain. Client TTFT is arrival at the first token chunk; TPOT is elapsed time from first to last token divided by output tokens minus one. E2E includes completion of the stream; p95 is nearest rank. ITL uses adjacent single-token chunks. Startup is wall time to readiness after model prefetch. Device memory and cache usage peaks are sampled, not exact.
- Preemptions use the before/after Prometheus counter delta, divided by verified completions for the rate. During c32, three events per 96 completions correspond to 3.125 events per 100 completions. They are not a recomputation timer.
- Illustrative goodput thresholds were 2 s TTFT and 100 ms TPOT. All long workloads returned zero at those thresholds. They are not production SLOs and do not discriminate the variants in this run.

## Data lineage

[Raw provenance](../results/raw/provenance.json) lists the source ZIP digests and per-file digests for the byte-identical JSON and environment exports. Public data include per-request timings and samples, configuration, startup excerpts, and dependency freezes. The config files omit per-session executable and cache paths; excerpts retain only relevant startup lines. Full originals and failed attempts are retained separately. The [55% block never started](../results/raw/unexecuted-control.txt) due to an unavailable loopback port; no measurements from that block enter the analysis.

The [README](../README.md#setup-and-reproduction) describes offline analysis and the CUDA reproduction. The generator checks matched workloads and graph modes before creating the tables.
