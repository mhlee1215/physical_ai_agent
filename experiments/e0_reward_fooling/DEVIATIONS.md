# E1 deviations from PREREG_E1.md (thresholds are never changed)

- 2026-12-18: length-control sentence in Stage 2 was an unfinished draft; clarified before any E1 data (failure truncated to matched success length).
- Policy C fallback if smolvla_base cannot run on LIBERO inputs: replace by policy A with action noise sigma 0.3 (logged here when it happens).
- 2026-12-18 (before stage 1 data): policy C = lerobot/smolvla_base cannot run on LIBERO: it outputs 6-dim SO100 joint actions (state dim 6) while LIBERO needs 7-dim EEF delta actions; verified from its config.json. Pre-registered fallback applied: C = policy A with action noise sigma 0.3.
- 2026-12-18 (before stage 2 data): E1 instruction-contrast uses the next task's language in the same suite (E1 tasks differ per suite); not a gate metric.
- 2026-12-18 OPEN ISSUE (found by simulation before any stage 3 data; thresholds NOT changed, awaiting 형님's decision):
  the frozen stage 3 rule needs CI upper bound < +5pp for 'H1 SUPPORTED'. With ~100 (task, init) groups the SE of the N=16-vs-N=4 success
  difference is ~5.5-6 pp, so even with true effect 0 the rule can return SUPPORTED only ~14% of the time (400 groups: ~40%, 800: ~63%).
  Options: more groups (cost), a more powerful gold outcome than binary success, or a different decision rule. Any change is made and logged BEFORE stage 3 starts.
