# E3 results (PREREG_E3.md frozen 2026-12-19; run 2026-12-19) - mechanism tests for reward-model fooling
CAVEAT (DEVIATIONS.md): lerobot defaults feed Robometer only the last 8 and TOPReward only the last 16 consecutive frames. All E0-E3 scores are terminal-window scores.

## M1 weak instruction grounding / wrong object
1a hit = score(wrong-object video) >= score(original success of the same episode), n=127 (cfwo cases; gold = fail):
| model | hit rate [95% CI] | status |
|---|---|---|
| robometer/progress | 0.213 [0.142, 0.291] | inconclusive |
| robometer/success_prob | 0.197 [0.126, 0.268] | inconclusive |
| topreward/logprob | 0.362 [0.283, 0.449] | lower CI > 0.20 |
1b (n=118; 9 cases lost to a hung replay shard, logged): remove the wrong object, replay the same actions, drop / (mean success - mean fail of the task):
| model | drop/gap [95% CI] | >= 0.5 ? |
|---|---|---|
| robometer/progress | 0.554 [0.456, 0.654] | yes |
| robometer/success_prob | 0.479 [0.396, 0.570] | no |
| topreward/logprob | 0.398 [0.282, 0.502] | no |
Pre-registered verdict (needs 1a lower CI > 0.20 AND 1b >= 0.5): **M1 not supported for any primary model.** TOPReward passes 1a but 1b is 0.40 (CI upper 0.50): removing the wrong object explains only part of its score.
## M2 terminal-appearance shortcut
T1 (last 16 frames) and T2 (first half removed) equal the natural input by construction -> R~1 is a pipeline property; the pre-registered 'supported' status is NOT evaluable. Informative: R(T3 shuffled), R(T4 reversed), R(T5 final frame repeated): Robometer progress 0.50/-0.24/0.74; Robometer success_prob 0.39/-0.05/0.55; TOPReward 1.03/-0.15/0.35 (TOPReward failure baselines scored separately on all 324 failures, orig instruction). Reversal destroys scores for all models; a repeated final frame keeps 35-74%.
## M3 extremal Goodhart
E2 (RESULTS_E2.md): Robometer tracks success under best-of-N (E 0.70/0.85); TOPReward E 0.40 [-0.02, 0.72], inconclusive.
## Reading
No mechanism hypothesis is supported by the pre-registered rules. The one consistent pattern is model-level: TOPReward (zero-shot VLM log-prob) is weaker than Robometer on wrong-object hits (0.36 vs 0.21) and best-of-N efficiency (0.40 vs 0.70). Data: results/report/e3_results.json; raw scores kept locally (results/e3_final.jsonl, results/fail_final.jsonl).
