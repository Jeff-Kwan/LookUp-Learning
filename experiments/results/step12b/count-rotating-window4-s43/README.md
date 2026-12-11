# count-rotating-window4-s43

- `epoch-*.json.gz` contains resumable active and prospective checkpoints at budget and width landmarks.
- `width-*.json.gz` contains executable and prospective state at exact measured width crossings when captured.
- [`final.json.gz`](final.json.gz) contains the last checkpoint.
- [`events.json.gz`](events.json.gz) records the candidate and publication history by epoch.
- [`active.json`](active.json) stores the exported shallow executable.

See the [archive index](../README.md) and [Step 12.b report](../../../../docs/reports/step12-b-constructive-mnist.md).
