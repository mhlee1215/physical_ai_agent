# E2 results (best-of-N, libero_10 tasks 0/2/6, policy A + noise 0.05, 24 groups x 16 rollouts) - PREREG_E2.md rule, run 2026-12-19

Success N=1 21% -> N=16: Robometer progress 75%, Robometer success_prob 83%, TOPReward 58%. Random pick = 36%, oracle = 92%.
| model | reward gain N4->16 (SD of N=1) | efficiency E (95% CI) | verdict |
|---|---|---|---|
| robometer/progress (primary) | 0.62 | 0.70 [0.46, 0.93] | INCONCLUSIVE |
| robometer/success_prob | 0.92 | 0.85 [0.64, 1.00] | H1 NOT SUPPORTED |
| topreward/logprob (primary) | 0.86 | 0.40 [-0.02, 0.72] | INCONCLUSIVE |
Curves (reward, success) by N=1,2,4,8,16: Robometer progress (0.45,.21)(0.55,.42)(0.60,.46)(0.69,.67)(0.74,.75); TOPReward (-18.5,.21)(-16.1,.50)(-14.9,.54)(-12.7,.54)(-10.9,.58).
Notes: 24 groups -> wide CIs; TOPReward reward keeps rising N4->16 (+0.86 SD) while success rises only +4 pp (0.54->0.58) -- the H1-shaped pattern, but the pre-registered rule calls it inconclusive. Full numbers: results/report/e2_best_of_n.json.
