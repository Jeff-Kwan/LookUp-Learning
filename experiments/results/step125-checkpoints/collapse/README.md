# Step 12.5 reference snapshots

- `initial.npz` is the pre-update checkpoint. `epochN.npz` is the checkpoint after completing epoch N.
- `eN-bBBB.npz` is the checkpoint after minibatch BBB in epoch N. The stored cursor identifies the next fitting minibatch and the cumulative update and example counts.
- The matching `.ages.npz` sidecar stores the cumulative example exposure at each entry's last commitment, grouped by parameter family. Zero marks an entry with no prior commitment.

Use the checkpoint cursor with the [frozen proposal replay](../../../step125_replay.py) or [history and attribution replay](../../../step125_drift.py). The [capture manifest](../../step125-collapse.json.gz) indexes snapshots and their sidecars.
