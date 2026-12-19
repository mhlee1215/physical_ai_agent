"""GPU(sim only, no policy): replay recorded actions. Modes:
  determinism: re-run N episodes through the POLICY is done in record.py; here we replay actions and compare
  cf: for each selected success, replay with CF in {cf_none, cf_swap, cf_remove}; render agentview at 448,
      write video448.mp4, joints.npy, relabel from simulator state, RMSE vs original joints.
Usage: python replay.py cf --src OUT --n 50 ; python replay.py determinism --src OUT --n 5
"""
import argparse, json, os, glob
import numpy as np
from common import write_json, joint_rmse, save_video
import sim_helpers as S


def make_le(meta, res):
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env
    cfg = LiberoEnvConfig(task=meta["suite"], task_ids=[meta["task_idx"]], observation_height=res, observation_width=res)
    venv = make_env(cfg, n_envs=1, use_async_envs=False)[meta["suite"]][meta["task_idx"]]
    return venv


def replay(venv, meta, actions, cf, res_frames=True, hide=None):
    from lerobot.envs.utils import prepare_canonical_observation as preprocess_observation
    venv.call('_max_episode_steps')
    le = venv._envs[0]; le = getattr(le, 'unwrapped', le); le.init_state_id = meta["init_idx"]
    obs, _ = venv.reset(seed=[meta["seed"]])
    info = S.apply_cf(le, cf)
    if hide: S.set_obj_pose(le, hide, np.array([5.0, 5.0, -5.0]))  # E3 1b: wrong object removed from the scene
    tgt = S.target_name(le); init_pos = S.obj_pos(le, tgt); init_sat = S.goal_satisfiers(le)
    joints, frames, success = [S.robot_joints(le)], [], False
    for a in actions:
        if res_frames:
            o = preprocess_observation(obs)
            frames.append((o["observation.images.image"][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
        if hide: S.set_obj_pose(le, hide, np.array([5.0, 5.0, -5.0]))
        if cf == "cf_remove" and "skipped" not in info: S.set_obj_pose(le, tgt, np.array([5.0, 5.0, -5.0]))
        obs, r, term, trunc, inf = venv.step(np.asarray(a, dtype=np.float32)[None])
        joints.append(S.robot_joints(le)); success = success or le._env.check_success()
    label, disp = S.label_episode(le, success, init_pos, init_sat) if cf != "cf_remove" else (("success" if success else "no_effect"), 0.0)
    return dict(joints=np.array(joints), frames=np.array(frames), success=bool(success), label=label, cf_info=info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["cf", "determinism", "natural448", "ctrl", "cfwo", "cfwo_rm"]); ap.add_argument("--map", default=None)
    ap.add_argument("--src", required=True); ap.add_argument("--n", type=int, default=50); ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--only-success", action="store_true")
    A = ap.parse_args(); si, sn = map(int, A.shard.split("/"))
    metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(A.src, "episodes", "*", "meta.json")))]
    succ = [m for m in metas if m["success"]]
    # balance the CF set across tasks
    by = {}
    for m in succ: by.setdefault(m["suite"], []).append(m)
    pick = []; k = 0
    while len(pick) < min(A.n, len(succ)):
        for s in by:
            if k < len(by[s]) and len(pick) < A.n: pick.append(by[s][k])
        k += 1
    if A.mode == "cfwo_rm":  # E3 1b: replay each cfwo case with the wrong object removed; --map JSON {episode_id: distractor}
        mp = json.load(open(A.map)); pk = [m for m in metas if m["id"] in mp]; pk = [m for k_, m in enumerate(pk) if k_ % sn == si]; res = []; cache = {}
        for m in pk:
            key = (m["suite"], m["task_idx"]); cache.setdefault(key, make_le(m, A.res))
            acts = np.load(os.path.join(A.src, "episodes", m["id"], "actions.npy"))
            r = replay(cache[key], m, acts, f"cf_swapwith:{mp[m['id']]}", res_frames=True, hide=mp[m["id"]])
            cd = os.path.join(A.src, "cf", m["id"], "cf_wrong_object_removed"); os.makedirs(cd, exist_ok=True)
            save_video(os.path.join(cd, "video448.mp4"), r["frames"])
            row = dict(id=m["id"], distractor=mp[m["id"]], label=r["label"], success=r["success"]); res.append(row); print(row, flush=True)
        write_json(os.path.join(A.src, f"cfwo_rm_results_{si}of{sn}.json"), res); raise SystemExit
    out = []; cache = {}
    if A.mode == "natural448": pick = [m for m in metas if (m["success"] or not A.only_success)]  # every episode re-rendered at 448
    if A.mode == "cfwo": pick = succ
    pick = [m for k_, m in enumerate(pick) if k_ % sn == si]
    if A.mode == "cfwo":
        res = []
        for m in pick:
            key = (m["suite"], m["task_idx"]); cache.setdefault(key, make_le(m, A.res))
            d = os.path.join(A.src, "episodes", m["id"]); acts = np.load(os.path.join(d, "actions.npy"))
            venv = cache[key]; venv.call("_max_episode_steps"); le0 = venv._envs[0]; le0 = getattr(le0, "unwrapped", le0); le0.init_state_id = m["init_idx"]
            venv.reset(seed=[m["seed"]]); cands = S.candidate_distractors(le0)[:6]; hit = None
            if S.target_name(le0) not in S.inner(le0).env.objects_dict: cands = []  # fixture/region target (drawer, stove): no swap possible
            for dn in cands:
                r = replay(venv, m, acts, f"cf_swapwith:{dn}", res_frames=False)
                if r["label"] == "wrong_object": hit = dn; break
            row = dict(id=m["id"], cf="cf_wrong_object", candidates=cands, distractor=hit, found=hit is not None)
            if hit:
                r = replay(venv, m, acts, f"cf_swapwith:{hit}", res_frames=True)
                cd = os.path.join(A.src, "cf", m["id"], "cf_wrong_object"); os.makedirs(cd, exist_ok=True)
                save_video(os.path.join(cd, "video448.mp4"), r["frames"]); row.update(label=r["label"], success=r["success"])
            res.append(row); print(row, flush=True)
        write_json(os.path.join(A.src, f"cfwo_results_{si}of{sn}.json"), res); raise SystemExit
    out = []; cache = {}
    for m in pick:
        key = (m["suite"], m["task_idx"])
        cache.setdefault(key, make_le(m, A.res))
        d = os.path.join(A.src, "episodes", m["id"]); acts = np.load(os.path.join(d, "actions.npy")); oj = np.load(os.path.join(d, "joints.npy"))
        for cf in (["cf_none", "cf_swap", "cf_remove"] if A.mode == "cf" else (["cf_noop_write"] if A.mode == "ctrl" else ["cf_none"])):
            if A.mode == "natural448" and os.path.exists(os.path.join(d, "video448.mp4")): continue
            r = replay(cache[key], m, acts, cf)
            cd = {"cf": os.path.join(A.src, "cf", m["id"], cf), "determinism": os.path.join(A.src, "determinism", m["id"], cf), "natural448": d, "ctrl": os.path.join(A.src, "ctrl", m["id"], cf)}[A.mode]; os.makedirs(cd, exist_ok=True)
            if A.mode in ("cf", "natural448"): save_video(os.path.join(cd, "video448.mp4"), r["frames"])
            np.save(os.path.join(cd, "joints_replay448.npy" if A.mode == "natural448" else "joints.npy"), r["joints"])
            row = dict(id=m["id"], cf=cf, rmse=joint_rmse(oj, r["joints"]), orig_success=m["success"], success=r["success"],
                       label=r["label"], cf_info=r["cf_info"], max_abs_diff=float(np.abs(oj[:len(r["joints"])] - r["joints"][:len(oj)]).max()))
            out.append(row); print(row, flush=True)
    write_json(os.path.join(A.src, f"{A.mode}_results_{si}of{sn}.json"), out)
