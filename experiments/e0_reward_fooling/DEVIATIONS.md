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

## G2 PASSED -> Stage 3 started (2026-12-18, ~17:30Z)
- Stage 2 (600 episodes; 276 success / 324 failures; B 85, C 183 failures): length-alone AUROC 0.971; length-matched paired AUROC robometer/progress 0.961 [0.945,0.976], robometer/success_prob 0.976 [0.963,0.988] (886 pairs). G2 (any model >=0.7) PASSED. Replay at 448 agreed with recorded success in 265/268 episodes checked at the time.
- TOPReward was NOT scored in Stage 2 (G2 needs only one model; saved ~2-3 GPU-h). It is scored on Stage 3 rollouts (primary model).
- Stage 3 scope (throughput, fixed before any stage-3 data): policy B, 20 (suite,task) x inits 0-4 = 100 groups, seeds 0..15 (seed 0 reused from stage 1). Ordered init-outer so any truncation stays balanced. Thresholds unchanged (efficiency rule in force).
- User (2026-12-18) pre-approved continuing straight to Stage 3 if G2 passed, budget about $8; ask again if exceeded.

## Stage 3 scope reduced to 80 groups (2026-12-18 19:10Z, throughput/budget only, outcome-blind)
- Measured recording rate ~2.2-2.7 ep/min (memory-limited to 9 workers; cgroup 62 GB), projecting ~9.4 h for the remaining 100-group plan -> over the ~$8 Stage 3 budget approved by 형님.
- Stage 3 is truncated to inits 0-3 per (suite,task): 80 groups x 16 seeds. Init-4 jobs are stopped once all init 0-3 jobs finish. No scores or success results had been looked at when this decision was made. Thresholds unchanged.

## Pipeline finding: reward models only see a trailing window (discovered 2026-12-19 during E3; affects interpretation of E0-E3, no thresholds changed)
- lerobot defaults used by score.py: Robometer `max_frames=8` (processor keeps `video[-8:]`), TOPReward `max_frames=16` (`video[:, -16:]`). So every score in E0, Stage 2 and E2 was computed on the LAST 8 (Robometer) / 16 (TOPReward) CONSECUTIVE frames of the 448 video (~0.4-0.8 s at 20 Hz), not on the whole episode.
- Consequence for E3 M2: T1 (last 16 frames) and T2 (first half removed) are identical to the natural input by construction, so R(T1)~1 is a pipeline property, not evidence about the model. The pre-registered M2 verdict 'supported via R(T1)>=0.8' is therefore NOT evaluable/vacuous; only T3 (shuffle), T4 (reversal), T5 (frozen final frame) carry information inside the window. Reported as such; thresholds not edited.
- Consequence for E0-E2: all results are 'terminal-window reward' results (this is also how the online per-step reward interface is used). Whole-episode scoring (frames subsampled over the full episode, `max_frames=None`) was not run; proposed as a separate pre-registered variant (E3b) needing 형님's approval.

## E3 1b: 9 of 127 cases lost to a hung replay shard (2026-12-19, outcome-blind)
- One cfwo_rm shard spun at 100% CPU for >80 min on its next libero_spatial episode (t4/t6/t8 cases) and was killed by me; 118/127 'wrong object removed' videos exist. 1b is computed on the 118 cases that have both videos. Missing ids: libero_spatial t4_i01_pB, t4_i07_pB, t6_i00_pA, t6_i03_pB, t6_i07_pA, t8_i00_pB, t8_i05_pA, t8_i07_pA, t8_i09_pA. No thresholds changed.
