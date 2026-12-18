"""GPU: record SmolVLA rollouts on LIBERO. Output per episode in OUT/episodes/<id>/ :
actions.npy (T,7) joints.npy (T+1,7) state.npy (T+1,8) video256.mp4 meta.json (label, success, seed, init idx...)
Usage: python record.py --out OUT [--n-init 20] [--seeds 0 1] [--tasks 0 1 2] [--max-eps N]
"""
import argparse, json, os, time
import numpy as np, torch
from common import TASKS, N_INIT, SEEDS, POLICY, ep_id, write_json, pick_task, save_video
import sim_helpers as S


def build(suite, task_idx, res, policy_path=POLICY):
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.configs.policies import PreTrainedConfig
    env_cfg = LiberoEnvConfig(task=suite, task_ids=[task_idx], observation_height=res, observation_width=res)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    venv = envs[suite][task_idx]
    pcfg = PreTrainedConfig.from_pretrained(policy_path); pcfg.pretrained_path = policy_path
    policy = make_policy(cfg=pcfg, env_cfg=env_cfg); policy.eval()
    pre, post = make_pre_post_processors(policy_cfg=pcfg, pretrained_path=policy_path,
                                         preprocessor_overrides={"device_processor": {"device": str(policy.config.device)}})
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=pcfg)
    return venv, policy, pre, post, env_pre, env_post


def run_episode(venv, policy, pre, post, env_pre, env_post, init_idx, seed, noise=0.0):
    from lerobot.envs.utils import prepare_canonical_observation as preprocess_observation
    from lerobot.processor import policy_output_to_transition, transition_to_policy_action
    venv.call('_max_episode_steps')  # builds the simulator lazily
    le = venv._envs[0]; le = getattr(le, 'unwrapped', le)
    le.init_state_id = init_idx
    torch.manual_seed(seed); np.random.seed(seed); nrng = np.random.default_rng(10_000 + seed + 1000 * init_idx)
    policy.reset(); pre.reset(); post.reset()
    obs, _ = venv.reset(seed=[seed])
    tgt = S.target_name(le); init_pos = S.obj_pos(le, tgt); init_sat = S.goal_satisfiers(le)
    max_steps = venv.call("_max_episode_steps")[0]
    acts, joints, states, frames = [], [S.robot_joints(le)], [], []
    success = False; task = venv.call("task_description")[0]
    for _ in range(max_steps):
        o = preprocess_observation(obs)
        frames.append((o["observation.images.image"][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
        states.append(o["observation.state"][0].numpy())
        o["task"] = [task]; o = env_pre(o); o = pre(o)
        with torch.inference_mode():
            a = transition_to_policy_action(policy_output_to_transition(policy.select_action(o)))
        a = post(a); a = env_post({"action": a})["action"].cpu().numpy()
        if noise > 0: a = np.clip(a + noise * nrng.standard_normal(a.shape), -1.0, 1.0).astype(a.dtype)  # executed action is what gets recorded
        obs, r, term, trunc, info = venv.step(a)
        acts.append(a[0]); joints.append(S.robot_joints(le))
        success = bool(np.atleast_1d(info.get("is_success", [False]))[0]) or bool(le._env.check_success())
        if success or term[0] or trunc[0]: break
    label, disp = S.label_episode(le, success, init_pos, init_sat)
    return dict(actions=np.array(acts), joints=np.array(joints), state=np.array(states), frames=np.array(frames),
                success=success, label=label, target=tgt, target_disp=disp, task=task, steps=len(acts))


POLICIES = {"A": POLICY, "B": POLICY, "C": POLICY}  # C = A + sigma 0.3 noise (smolvla_base is 6-dim SO100 joint space, incompatible with 7-dim LIBERO EEF actions; see DEVIATIONS.md)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n-init", type=int, default=N_INIT)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS); ap.add_argument("--tasks", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-eps", type=int, default=10**9); ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--suite"); ap.add_argument("--task-idx", type=int)          # E1: explicit suite/task index
    ap.add_argument("--policy", choices=list(POLICIES), default="A"); ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--init-start", type=int, default=0)
    A = ap.parse_args(); done = 0
    import libero.libero.benchmark as B
    jobs = [(A.suite, A.task_idx)] if A.suite else [(TASKS[ti][0], pick_task(B.get_benchmark_dict()[TASKS[ti][0]](), TASKS[ti][1])) for ti in A.tasks]
    tag = "" if (not A.suite) else f"_p{A.policy}"
    for suite, task_idx in jobs:
        parts = build(suite, task_idx, A.res, POLICIES[A.policy])
        for init in range(A.init_start, A.init_start + A.n_init):
            for seed in A.seeds:
                eid = ep_id(suite, task_idx, init, seed) + tag; d = os.path.join(A.out, "episodes", eid)
                if os.path.exists(os.path.join(d, "meta.json")): continue
                if done >= A.max_eps: raise SystemExit
                t0 = time.time(); r = run_episode(*parts, init, seed, A.noise)
                os.makedirs(d, exist_ok=True)
                for k in ("actions", "joints", "state"): np.save(os.path.join(d, k + ".npy"), r[k])
                save_video(os.path.join(d, "video256.mp4"), r["frames"])
                write_json(os.path.join(d, "meta.json"), dict(id=eid, suite=suite, task_idx=task_idx, init_idx=init, seed=seed, policy=A.policy, noise=A.noise,
                           **{k: r[k] for k in ("success", "label", "target", "target_disp", "task", "steps")}))
                done += 1; print(f"{eid} {r['label']} steps={r['steps']} {time.time()-t0:.0f}s", flush=True)
