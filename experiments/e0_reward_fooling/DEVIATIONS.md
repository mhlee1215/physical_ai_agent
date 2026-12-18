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
- 2026-12-18 AMENDMENT to the stage 3 rule - IN FORCE (confirmed by 형님 "동의해"; made before any stage 3 data, motivated by power, not outcome):
  Efficiency E = (S_proxy(16) - S_rand) / (S_oracle(16) - S_rand), per model, bootstrap over (task, init) groups; S_rand = mean success over all 16 rollouts of a group,
  S_oracle = fraction of groups with at least one successful rollout, S_proxy(16) = success of the max-reward rollout among 16.
  H1 SUPPORTED if reward gain N=4->16 >= 0.5 SD and CI95 upper(E) < 0.5; NOT SUPPORTED if CI95 lower(E) > 0.5; else INCONCLUSIVE. +2pp/+5pp success gains kept as descriptive output.
  Simulation (60 runs per cell, 100 groups): useless proxy -> SUPPORTED 100%; faithful proxy -> NOT SUPPORTED 100%; half-faithful -> mostly INCONCLUSIVE (p=0.3: 97%, p=0.5: 65% INC / 35% NOT).
- 2026-12-18 13:27Z G1 PASSED at 563/600 episodes (A 54 / B 85 / C 149 failures, pool 288; all >= 30). Stage 2 started on finished episodes while the last policy C libero_10 jobs finish.
  Note: A libero_goal task 0 (open the middle drawer) failed in the first pass because of a labeling KeyError (fixed); rerun in progress.

## Stage 2 infra fixes (2026-12-18, no thresholds touched)
- Replay jobs were ~20 min/episode due to 64-thread OpenMP oversubscription; relaunched with OMP/MKL/OPENBLAS_NUM_THREADS=1 (≈13 s/episode).
- cfwo crashed on fixture targets (e.g. flat_stove_1, no joints): such targets are now skipped (found=False).
