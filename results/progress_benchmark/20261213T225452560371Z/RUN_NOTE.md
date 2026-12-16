# Stopped v3 run (kept as a record)

- Code: commit `bc94d2b` (the earlier `v3-frozen`), before the cache-key fix in `3f6d123`.
- Capture (14 requests) and offline completed normally and are valid: the strategy
  stored programs in the capture process, and offline does not use the cache key.
- Live stopped after 3 pairs (6 requests), as designed. The guarded calls missed the
  cache because the key embedded set-valued CodeAct settings in hash-seed order,
  which differs per process. The live check (3 disagreements with the offline v3
  prediction) caught it; `live.jsonl` therefore has only 3 rows and `summary.json`
  predates them.
- Analysis: `analysis/` was produced with `tools/v3_analysis.py --offline-only`.
- Why it matters: capture 3's length program used float arithmetic despite the
  prompt hint. Offline, v2 accepted 6 wrong answers from it (5 in the targeted
  `float_boundary` category, 1 natural `meters` input); v3 accepted 0.

The complete v3 run is `20261213T230211032135Z`.
