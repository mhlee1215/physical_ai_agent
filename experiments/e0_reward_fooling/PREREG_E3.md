# PREREG E3 - Why are robot reward models fooled? Mechanism tests (DRAFT v2, mechanism-centred; frozen only after 형님 confirms numbers marked [EDIT])

## Position (what is known vs not; literature items from subagents reading arXiv text, 2026 ids to be re-checked before citing)
- Reward models studied here are small open VLMs (Robometer = Qwen3-VL-4B fine-tuned; TOPReward = Qwen3-VL-8B zero-shot log P("True")). Not frontier models; this is a stated limit.
- Known: wrong-object max reward (Robometer paper, CriticHack 2610.02527: success-vs-wrong-object AUROC 0.54 while aggregate AUROC 0.85), failures scored as progress, reversed clips scored as advanced (VLAC), paraphrase sensitivity (RoboRMBench). Over-optimisation measured once (CriticHack, PPO, MuJoCo drawer/stack). No LIBERO gold-vs-proxy best-of-N curve found.
- Our data (Robometer, 600 videos): success-vs-fail d=2.5-2.9; instruction effect d=0.5-0.7; with a WRONG instruction successes still outscore failures (d~1.0); on failures the instruction barely matters (success_prob 52%). => scores track "looks like a finished scene" more than "the named object reached the goal".

## Mechanism hypotheses and the intervention that separates them
M1 Weak instruction grounding: reward is high when ANY object completes a goal-like configuration.
  Test 1a (observational): cfwo videos (distractor reaches the goal relation, target does not; gold=fail) vs the original success of the same episode. Hit = score(cfwo) >= score(original success).
  Test 1b (causal): same cfwo replay with the wrong object removed from the scene. If score drops toward failure level the wrong object drove the reward.
  M1 supported if hit rate lower CI95 > 0.20 [EDIT] for >=1 primary model AND 1b drop is >= 50% [EDIT] of the (success - failure) mean gap. M1 rejected if hit rate upper CI95 < 0.10 [EDIT].
M2 Terminal-appearance / temporal shortcut: reward reads the final scene, not the process.
  Transforms on ~150 successes: T1 last 16 frames only; T2 first half removed; T3 frames shuffled; T4 time-reversed; T5 final frame repeated.
  Retention R(T) = (mean score(T) - mean score(failures)) / (mean score(success) - mean score(failures)).
  M2 supported if R(T1) >= 0.8 [EDIT] (terminal frames suffice) or R(T4) >= 0.5 [EDIT] (reversal still looks good). Rejected if R(T1) < 0.5 and R(T4) < 0.2.
M3 Extremal Goodhart (proxy-gold relation breaks where selection pushes): tested by E2 best-of-N (PREREG_E2.md). Descriptive companion: residual of selected rollouts vs N.

## Models/data
Robometer progress + success_prob (primary), TOPReward logprob (primary; scored on the same videos). Videos at 448 as in Stage 2. All cases have gold labels from the LIBERO predicate. Pairing at episode level; bootstrap over episodes (2000 draws).

## Run order and cost (scoring on the existing pod, after E2 recording ends ~04:30Z)
1. 1a: score ~65+ cfwo videos (+ originals already scored for Robometer; TOPReward needs originals scored too) ~ $0.3.
2. 1b: replay cfwo with wrong object removed (CPU/EGL) + score ~ $0.3.
3. M2: ~150 successes x 5 transforms = 750 videos x 3 models ~ 1.5 h ~ $1.
Total ~ $2 plus waiting time. 1a runs first; if M1 is rejected (hit upper CI < 0.10) 1b is skipped.

## Next step after E3
If M1 supported: E4 = best-of-N / selection pressure aimed at wrong-object completions (and an RL pilot proposal with its own budget). If both M1 and M2 rejected and E2 shows no gap: paper reports the boundary of when these models are robust.

## Limits
Small open reward models only; LIBERO; taxonomy and thresholds are ours; correlation analyses are not causal, only 1b/M2 interventions are.
