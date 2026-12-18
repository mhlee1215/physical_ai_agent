# E1 deviations from PREREG_E1.md (thresholds are never changed)

- 2026-12-18: length-control sentence in Stage 2 was an unfinished draft; clarified before any E1 data (failure truncated to matched success length).
- Policy C fallback if smolvla_base cannot run on LIBERO inputs: replace by policy A with action noise sigma 0.3 (logged here when it happens).
- 2026-12-18 (before stage 1 data): policy C = lerobot/smolvla_base cannot run on LIBERO: it outputs 6-dim SO100 joint actions (state dim 6) while LIBERO needs 7-dim EEF delta actions; verified from its config.json. Pre-registered fallback applied: C = policy A with action noise sigma 0.3.
- 2026-12-18 (before stage 2 data): E1 instruction-contrast uses the next task's language in the same suite (E1 tasks differ per suite); not a gate metric.
- 2026-12-18 OPEN ISSUE (found by simulation before any stage 3 data; thresholds NOT changed, awaiting 형님's decision):
  the frozen stage 3 rule needs CI upper bound < +5pp for 'H1 SUPPORTED'. With ~100 (task, init) groups the SE of the N=16-vs-N=4 success
  difference is ~5.5-6 pp, so even with true effect 0 the rule can return SUPPORTED only ~14% of the time (400 groups: ~40%, 800: ~63%).
  Options: more groups (cost), a more powerful gold outcome than binary success, or a different decision rule. Any change is made and logged BEFORE stage 3 starts.
  Additional power note: the +5pp 'NOT SUPPORTED' threshold is reachable only when the policy's per-rollout success rate is low. With a perfect reward and success rate p, the best-of-N
  gain from N=4 to N=16 is (1-(1-p)^16)-(1-(1-p)^4): p=0.5 -> +6pp, p=0.7 -> +1pp, p=0.2 -> +38pp. Policy B/C success rates from stage 1 decide which policy is informative for stage 3.
- 2026-12-18 DECISION by 형님: frozen thresholds stay unchanged (changing only ours would look like tuning). The thresholds (0.5 SD / +2pp / +5pp / AUROC 0.7) are Claude's own pre-registered proposal,
  NOT values taken from other papers; comparison against specific prior papers is added only if 형님 names them. Stage 3 verdict follows the frozen rule even if it is INCONCLUSIVE because of low power;
  the full selection curves with CIs are reported descriptively alongside. Increasing the number of groups is allowed (not a threshold change) but needs a re-quoted budget and 형님's yes first.
