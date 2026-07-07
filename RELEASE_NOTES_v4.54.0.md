# Release Notes — v4.54.0 (E119 short-cycle 50+ radar + high-hit method intersection numbers)

**Release date**: 2026-07-07

## Summary

Three user asks on 2026-07-07: (1) several methods in MULTI_50_TRACKER clear 50%+ **multiple times within short cycles** — optimize the report so the user can **catch the 10+ hit day in time**; (2) in YESTERDAY_HITS, study the **intersection numbers of the top high-hit methods** (the "ideal high-density numbers"); (3) when publishing the day's recommendation, surface the **day's top-hit method and the intersection numbers** as a forward-looking pick.

1. **Task 1 — 📡 short-cycle high-frequency radar (`Tools/multi_50_tracker.py`).** A new radar section (placed after today's recommendations, before the full table) collects only the high-frequency methods whose average 50+ gap is ≤ 20 draws, sorted by cycle progress descending. Each row carries an alert light — **🎯** = clearly past its average cycle (worth watching every draw), **⚡** = at the cycle threshold (±2 draws, due now), **❄️** = just hit or still early — plus the method's current number pool. JSON gains `short_cycle_radar` / `radar_max_gap`. One glance at the lights tells the user which methods' 10+ days are near.
2. **Task 2 — 🤝 high-hit method intersection (`Tools/yesterday_hit_report.py`).** YESTERDAY_HITS.md gains a retrospective intersection section: yesterday's Top-10 **distinct pools** (identical pools merged into one vote) vote per number; numbers with ≥ 2 votes are listed by vote count descending with ✅ hit marks, followed by an **intersection-hit verification** line (2026-07-07 live check: 12/27 = 44% of intersection numbers drawn; 12 of 24 ≥3-vote consensus numbers hit = 50%). This lets the user audit how the "high-hit intersection" construction actually performs.
3. **Task 3 — `Tools/daily_top_intersection.py` (new, production).** The forward-looking counterpart: union of **yesterday's Top-8 high-hit methods** and the **multi-50+ short-cycle radar methods** (≥2 historical 50+ days, avg gap ≤ 20 draws), take their *today* pools, dedup identical pools, vote per number, and publish: 🏆 the day's top-hit method (yesterday's champion + its today pool), 🤝 today's intersection numbers (≥2 votes, descending — the requested high-density trimming order; take the top N for a small ticket), and 📋 the candidate-method detail table. Writes `TODAY_TOP_INTERSECTION.md` + `today_top_intersection.json`; wired into `Tools/run_daily.py` (kl8 only, right after multi_50_tracker).

> **Honest scope**: all three outputs state it explicitly — per-number forward probability stays pinned at 25% (i.i.d. Bernoulli), a size-20 pool clears 50% next draw with constant probability 0.47%; the radar cadence and the intersections are **descriptive** statistics (coverage overlap / historical rhythm), not probability edges (E104–E112; day-after regression to ≈25%, E106/E108).

## 1. Short-cycle radar (`Tools/multi_50_tracker.py`)

- New constants: `RADAR_MAX_GAP = 20` (avg 50+ gap bar), `RADAR_IMMINENT_SPAN = 2` (± draws that count as ⚡ imminent).
- Radar rows: alert light, method, category, 50+ frequency ("3×/48天, 约16天/次"), draws since last 50+, cycle-progress readout, recent-trend arrow, and the current pool inline.
- JSON: `short_cycle_radar` (list of radar entries) and `radar_max_gap` echo the config for downstream consumers (`daily_top_intersection.py` reuses the same bar).

## 2. Retrospective intersection (`Tools/yesterday_hit_report.py`)

- Yesterday's Top-10 by hit rate, **after pool-dedup** (identical pools collapse to one vote so clone configs cannot stuff the ballot).
- Intersection list = numbers with ≥ 2 votes, vote-count descending, ✅ marking actual hits; verification lines report the drawn fraction of all intersection numbers and of the ≥3-vote consensus subset.

## 3. Forward intersection (`Tools/daily_top_intersection.py`, production)

- Candidate sources (union): yesterday's Top-K (default 8) + radar methods (`MIN_50 = 2`, `RADAR_MAX_GAP = 20`); methods without a today pool are dropped; identical today-pools merge into a single vote.
- Output sections: 🏆 day's champion + its today pool; 🤝 intersection numbers (`CORE_MIN_VOTES = 2`, display capped at 20, full list in JSON); 📋 candidate detail table with source labels (昨日Top / 多次50+雷达) and merged-pool annotations.
- Wired into `run_daily.py` for kl8 immediately after the multi-50 tracker, with the standard non-fatal `try/except` guard.

## 4. Tests

- `tests/test_daily_top_intersection.py` (9, new): yesterday-Top-K selection, no-today-pool exclusion, identical-pool dedup to one vote, radar-method inclusion, intersection voting + core numbers, champion headline, honest + deterministic rendering, empty-data safety, file outputs.
- `tests/test_multi_50_tracker.py` (+5): radar admits only short-cycle methods, sorts by cycle progress, ⚡ imminent alert, section placement/content, empty safety.
- `tests/test_yesterday_hit_report.py` (+3): intersection vote ordering + hit verification, same-pool dedup, empty safety.
- Full suite: **593 passed, 2 skipped**.

## 5. Version

- `pyproject.toml` 4.53.0 → **4.54.0**; `CHANGELOG.md` updated; memory (E119) appended.
