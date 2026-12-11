# Step 12.a executable and trajectory archive

- `*-active.json` stores the latest published shallow executable for a condition. Load the file with `lcl.constructive.ShallowProgram.from_payload`.
- `*-e100.json.gz` and `*-e300.json.gz` store fitting-budget checkpoints. Each contains the condition and partition, published executable, attempted and accepted trajectories, candidate snapshots, gain and resource counters, and the prospective optimizer and RNG needed for continuation.
- [`analysis.json.gz`](analysis.json.gz) stores the packed audit, fixed-width reference replays, matched-exposure, width and CPU comparisons, and paired compression inference timings.

Filenames encode the task or repair, prospective bank size (`k`), policy, circuit seed (`s`), development window (`d`), observation regime, initializer, and width cap. Extra suffixes identify a warm fork or online consolidation. Use the [Step 12.a report](../../../docs/reports/step12-a-constructive-lcl-learning.md) for interpretation and exact reproduction commands.
