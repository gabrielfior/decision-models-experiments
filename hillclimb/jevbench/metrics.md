# Metrics

- **correct** (binary, headline): the decision model's top option equals JevBench's expected answer for that item. The official harness total (`jev_official_plain` in each `summary.json`) is the number reported; the per-item local argmax should match it to within ~1 item.
- **brier** (lower is better): squared error of the temperature-scaled option distribution against the one-hot answer.
- Selection signals (not in results.jsonl): `dev_plain_acc` (1,000 committed dev rows, in-distribution) and `harddev_plain_acc` (held-out synthetic and distilled rows covering JevBench's hard families). Rounds are kept or reverted on these, never on JevBench.
