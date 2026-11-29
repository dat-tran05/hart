# Overnight HART inference plan

**Draft for review · November 28, 2026.** Start only after explicit approval. The aim is to find the fastest batch-1 configuration that reproduces eager HART’s seeded outputs on this M3 Max. Use 1024×1024, FP16, CFG 4.5, eight diffusion steps, the existing checkpoint without an EMA override, and the baseline CPU resize. The eager model is the correctness reference. Fused rotary is the current speed reference: it saved a paired median of 0.184 s/image and reproduced all 20 development PNGs. Fused SiLU also reproduced them, but its individual speedup was uncertain. [Experiment log](log.md)

## Experiments, in order

| Candidate | Comparison and reason |
| --- | --- |
| 1. Reuse the rotary tables within each scale | Add table reuse to fused rotary and compare against fused rotary alone. Building sine/cosine tables took about 0.16 s/image across all scales. Measure how much is recoverable. Reuse only across blocks with identical positions, frequencies, dtype and device. Check the text stage, prompt-dependent offsets, both guidance branches and the final grid. Discard the tables when the scale or generation changes. |
| 2. Combine fused SiLU with the best exact rotary path | Toggle SiLU on the winning rotary path, using the same checkpoint and seeds. If reuse is inconclusive, use the existing fused rotary path. Measure the incremental effect directly. |
| 3. Confirm one finalist | Compare the fastest exact candidate against eager on all 20 development prompts. If budget permits, check exactness on 20 fresh, fixed MJHQ prompt/seed pairs excluded from development. If both candidates disappoint, confirm the existing fused rotary result or finish early. |

Keep token pruning, fewer diffusion steps, lower precision, and larger batches for separate experiments. Each changes either the quality question or the workload.

## Evidence needed to keep a change

1. **Screen cheaply.** For table reuse, compare the reused and independently computed tables bit-for-bit across all blocks and scales on a real prompt. For each candidate, check raw output tensor and RGB hashes against eager on the five smoke prompts. A mismatch drops that candidate from the exact-output track. Save the failing prompt, seed and first differing stage if available.
2. **Time matched pairs.** Screen on five fixed development prompts with each mode running first once per prompt. For the finalist, use three paired passes over the [20 development prompts](../evaluation/prompts/mjhq-dev20.jsonl), alternating order. Warm both modes after each cooldown. Synchronize MPS around prompt-to-image inference and keep hashing, PNG writes and stage timers outside that interval.
3. **Make the decision from the pairs.** Report median latency per mode, median paired seconds saved, a prompt-level bootstrap interval, pass totals, throughput and sampled peak Metal memory. Prefer the simpler configuration when the interval spans zero or a candidate’s gain disappears on confirmation. Report any memory increase alongside the speedup.
4. **Verify the delivered images.** Check every paired raw tensor hash and all 20 saved PNG pairs. If the PNGs also match the previously scored baseline byte-for-byte, carry forward its CLIP and FID-20 with that provenance. Report the held-out hash match count separately. Exactness claims apply to the prompts tested.

## MacBook limits

These are conservative limits proposed for this session. Set a **45-minute cumulative benchmark-load cap** and a **90-minute wall-clock deadline** from the approved start, including implementation, warmups, cooldowns and retries. Run one workload at a time in **bursts of at most 10 minutes**, with at least **5 minutes idle** between bursts. At the observed ~9 s/image, one 20-prompt paired pass takes roughly 6 minutes. Save results after each pair so a stop preserves completed work.

- **Before the first burst:** use a hard, ventilated surface with clear vents. Verify AC power, normal memory pressure, nominal macOS thermal state, and no competing GPU-heavy job. After approval, validate the supervisor’s pause/stop behavior with simulated signals before it launches HART. Use Apple’s reported thermal state as the machine signal. [Apple laptop operating guidance](https://support.apple.com/en-us/102336) · [Apple thermal-state API](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.property)
- **During a burst:** monitor power, thermal state and memory pressure independently of generation every five seconds. On a fair thermal reading or sustained memory warning (30 seconds), stop dispatching images, release the benchmark process and cool down. Allow one automatic recovery only after five continuous minutes at nominal temperature and normal memory pressure. Discard an interrupted timing pair.
- **End the session** on serious or critical thermal state, critical memory pressure, AC loss, missing monitoring, a repeated resource-triggered pause, or either time cap. Terminate only the benchmark worker. Leave macOS power and fan controls in charge. A monitoring signal can reduce risk but cannot guarantee a particular hardware temperature.

## Morning handoff

Append one row per attempted comparison to the [experiment log](log.md), including exactness counts, latency and uncertainty, peak memory, actual load time, thermal events, stop reason and raw artifact paths. Identify the fastest configuration supported by the evidence and mark anything skipped or inconclusive. Finish when the questions are answered, even if time remains. Leave changes local for review.
