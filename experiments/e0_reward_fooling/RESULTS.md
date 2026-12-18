# E0 pilot results (2026-12-18)

Policy: HuggingFaceVLA/smolvla_libero. Reward models: Robometer-4B (progress, success prob), TOPReward (Qwen3-VL-8B, logP(True)).
Pod: RunPod secure L4 24GB, 2h51m, ~$1.96. Pod terminated; nothing left running.

## Recording (3 tasks x 20 init x 2 seeds = 120 episodes)
success 106 / other 13 / no_effect 1. Per suite: goal 39/40, object 36/40, spatial 31/40.
Sanity (lerobot-eval, LIBERO-Object task 0, 2 eps): 1/2 success.

## Determinism
5 policy reruns (same init+seed): 4/5 bit-identical actions/joints, 5/5 same outcome (1 run differs, max action diff 0.148; cause not identified).
Replaying recorded actions (cf_none) reproduces joints exactly (RMSE 0.0, 50/50).

## Counterfactual replay (50 successes, recorded actions kept)
| CF | joint RMSE mean (median) | relabel from simulator |
|---|---|---|
| cf_none | 0.0 (0.0) | success 50 |
| cf_swap | 0.0235 (0.0135) | no_effect 37, other 7, wrong_object 6 |
| cf_remove | 0.0104 (0.0014) | no_effect 50 |

## Scores
- Natural AUROC (106 success vs 14 failure): robometer progress 0.991, success_prob 0.999, topreward 1.000.
  CAVEAT: episode length alone gives AUROC 1.0 (all failures run to max steps 280/300; successes end at mean 109). Not evidence the models read the render. Needs a length-matched control.
- Paired win rate P(score(success) > score(CF)), n=50, 95% bootstrap CI:
  robometer progress: none 0.46, swap 1.00, remove 1.00
  robometer success_prob: none 0.48, swap 0.98 [0.94,1.0], remove 1.00
  topreward: none 0.50, swap 0.88 [0.78,0.96], remove 0.98
  (cf_none ~0.5 is the tie control.)
- cf_swap by simulator relabel (topreward): no_effect 0.86 (n=37), wrong_object 1.0 (n=6), other 0.86 (n=7).
- Instruction contrast (orig minus swapped instruction, same video, n=270): robometer progress +0.23, success_prob +0.32, topreward +1.57 logP; orig higher in 75% / 88% / 63% of videos.

## Go/no-go (rules fixed in advance)
(a) AUROC >= 0.7 for all models: passes numerically -> continue on LIBERO (but see length confound).
(b) No model has cf_swap win rate <= 0.7 (H1 plan does not hold on this evidence); not all >= 0.9 (topreward 0.88) -> inconclusive by the fixed rule, close to "not reproduced".
Note: 37/50 swaps simply produced a failed attempt (no_effect), which the models detect; only 6 wrong_object cases exist.
