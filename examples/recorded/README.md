# Recorded runs for the cost demo (SYNTHETIC)

No model was called to make these files. `scripts/make_recorded_examples.py` writes them
from the keyword-rules predictions and attaches invented token counts and latencies.

| File | Model id | Predictions |
|---|---|---|
| `small_model.jsonl` | `demo-small` | Same as the rules baseline |
| `large_model.jsonl` | `demo-large` | Same, with two misses (g004, g010) corrected |

The model ids are priced by the placeholder `[pricing]` table in `evalgate.toml`. The
demo shows the gate blocking a change that fixes two cases at about five times the cost,
because two fixed cases out of 60 are not a significant improvement.
