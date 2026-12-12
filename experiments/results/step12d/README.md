# Step 12.d continuous plasticity archive

- [Study data](analysis.json.gz) records population metrics, CPU phases, per-epoch plasticity and interference, and read-only prospective checkpoint measurements.
- [Acquisition](acquisition/README.md) contains the historical activation-only executable and checkpoints.
- [Turnover](turnover/README.md) contains the historical executable and checkpoints with sampled retirement.
- [Readiness floor](readiness-floor/README.md) contains the five-epoch acquisition follow-up.
- [Tanh readiness](tanh-readiness/README.md) contains the five-epoch probability follow-up.
- [Tanh turnover](tanh-turnover/README.md) contains the matched acquisition and retirement follow-up.
- [Signed recurrent tanh](recurrent-tanh/README.md) contains the matched five-epoch comparison with floored turnover.
- [Activation-only floor](asymmetric-floor/README.md) contains the matched five-epoch turnover comparison.
- [Twenty-epoch retirement floor](floor20/README.md) contains the matched turnover trajectories and checkpoints.
- [Prospective inertia](inertia/README.md) contains the five-epoch signed and floored turnover runs.
- [Retired-module recycling](recycling/README.md) contains the five-epoch signed turnover run with recycling.

- [Synthetic recycling](synthetic/README.md) contains the complete synthetic task trajectories.
- [Presence rules](presence-rules/README.md) contains the matched deterministic and shifted stochastic runs.
- [Evidence distributions](evidence-dist/README.md) contains the verified replay histograms.

- [Unified additive readiness](unified/README.md) contains the current learner’s verification run.

The [research report](../../../docs/reports/step12-d-continuous-plasticity.md) describes the measurements and reproduction commands.
