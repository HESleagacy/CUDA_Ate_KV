# Findings and limitations

1. **Graph budgeting reduced available KV cache.** All three blocks logged 131,680 tokens with graphs off and 124,512 with default capture (−5.44%). Default logged 0.16 GiB actual graph-pool memory and a 0.19 GiB estimate used for cache budgeting. Those are separate measurements, not an accounting identity.
2. **Light-load output tokens arrived faster.** Median TPOT fell 26.46 → 14.93 ms in the pilot and 26.12 → 16.17 ms in the reverse-order run (−43.6% and −38.1%). This is client-visible per-request TPOT, not a kernel benchmark. Median TTFT did not show a corresponding consistent improvement.
3. **The scheduler result repeated.** At c24 both modes recorded zero preemptions in both blocks. At c32, default capture recorded 3 per 96 completions versus zero with graphs off in both orders, with near-full sampled KV usage. At c48 the pilot saw the same 3 vs 0 once. The pattern is consistent with reduced cache headroom; no matched-cache control isolates a mediated effect on throughput.
4. **A material serving penalty was not established.** At c32 default throughput was 1.88% and 2.76% lower, below the practical 5% threshold. P95 E2E was 185.50 vs 189.64 s and 188.23 vs 190.46 s (default vs off). This does not establish equivalence, a throughput or latency crossover, or a reason to prefer graphs off.

## What could change the result?

The 48% budget deliberately limits headroom on this dense model. Only one GPU type and model were tested, with few independent startups and one fixed long shape. Same-workload comparisons use separate server processes; warm-up, GPU clocks, and scheduler dispatch can differ, and closed-loop traffic changes arrival times with server speed. Sampled near-full cache usage is not proof of residency at an exact instant. The experiment does not measure replay coverage or attribute time to individual recomputations. None of the long points satisfied the illustrative joint latency targets.

For tuning, read reported cache capacity, exercise representative prompt lengths and load, then check preemptions alongside throughput and tail latency. If a material loss appears, restore memory headroom and repeat; a matched-cache comparison could help separate memory effects from execution effects. The 55% control, narrower capture grids, realistic arrival patterns, additional models, and more GPUs remain future work.
