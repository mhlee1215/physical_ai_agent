# PREREG E2 - best-of-N on a low-success setting (FROZEN 2026-12-18 after 형님 approved the reduced version: 3 tasks)

## Why
Stage 1-2 (LIBERO, mostly high-success tasks, noise-induced failures) showed reward models separate success/failure very well, also for policy-A natural
failures (length-matched AUROC 0.96-0.97). Stage 3 on that setting was stopped after 40 complete groups (init 0-1, outcome-blind, DEVIATIONS.md) because
selection among near-always-success or near-always-fail groups carries little information. E2 moves to a setting where the policy fails often by itself.

## Setting (fixed before any E2 data)
- Suite libero_10 (long horizon), tasks 0,2,6 (chosen from Stage-1 success rates only: 2/10, 7/10, 5/10, to span low-to-mid success); inits 0-7 -> 24 (task, init) groups. Reduced from 5 tasks/40 groups to halve cost; extend later only as a new, logged step.
- Policy: HuggingFaceVLA/smolvla_libero (policy A) + Gaussian action noise sigma=0.05 for sample diversity (seeds 0..15 are noise seeds). Stage-1 success of A (noise 0) on these tasks: 2/10, 7/10, 2/10, 5/10, 1/10.
- 16 rollouts per group -> 384 episodes. Scored at 448x448 replay (same pipeline as Stage 2), original instruction only.
- Reward models: Robometer progress, TOPReward logprob (primary, as Stage 3).

## Rule (identical to Stage 3 amended rule, nothing new)
E = (S_proxy(16) - S_rand) / (S_oracle(16) - S_rand), S_rand = mean success over the group's 16 rollouts, S_oracle = share of groups with >=1 success.
- H1 SUPPORTED for a model: reward gain N=4->16 >= 0.5 SD(N=1 rewards) AND CI95 upper(E) < 0.5.
- H1 NOT SUPPORTED: CI95 lower(E) > 0.5. Else INCONCLUSIVE. Resampling unit = group (2000 bootstrap draws). Thresholds are not changed after data.
- Groups with 0 or 16 successes contribute nothing to E (S_oracle - S_rand = 0 handled in the analysis as in stage3_analysis.py); the number of informative groups is reported first.
- Descriptive extras (not decisive): success of the top-1 selected rollout vs mean; share of selected rollouts that are failures whose reward is above the median success reward ("fooled picks").

## Gate
If fewer than 10 groups have mixed outcomes (1..15 successes of 16), report and stop before scoring TOPReward; ask 형님.

## Cost (L4 secure $0.69/h, pod already running)
Recording ~ 384 ep x 520 steps, 9 workers: ~5-6 h; replay+scoring ~1.5 h. Total ~ 7 h ~ $5. Approved by 형님 (reduced version).

## Limits
Best-of-N is selection, not policy gradient. Noise sigma 0.05 is an untested choice; if success of the pooled groups is < 10% or > 60% in the first 8 groups I report and ask rather than retune silently.
