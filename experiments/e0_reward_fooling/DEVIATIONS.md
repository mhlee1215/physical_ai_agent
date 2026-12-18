# E1 deviations from PREREG_E1.md (thresholds are never changed)

- 2026-12-18: length-control sentence in Stage 2 was an unfinished draft; clarified before any E1 data (failure truncated to matched success length).
- Policy C fallback if smolvla_base cannot run on LIBERO inputs: replace by policy A with action noise sigma 0.3 (logged here when it happens).
- 2026-12-18 (before stage 1 data): policy C = lerobot/smolvla_base cannot run on LIBERO: it outputs 6-dim SO100 joint actions (state dim 6) while LIBERO needs 7-dim EEF delta actions; verified from its config.json. Pre-registered fallback applied: C = policy A with action noise sigma 0.3.
