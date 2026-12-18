import json, numpy as np, sys
import replay as R, sim_helpers as S
m = json.load(open("/workspace/e0/test/episodes/libero_object_t0_i00_s0/meta.json"))
acts = np.load("/workspace/e0/test/episodes/libero_object_t0_i00_s0/actions.npy")
venv = R.make_le(m, 256)
from lerobot.envs.utils import prepare_canonical_observation as P
for cf in ("cf_none", "cf_swap", "cf_remove"):
    venv.call("_max_episode_steps"); le = venv._envs[0]; le = getattr(le, "unwrapped", le); le.init_state_id = m["init_idx"]
    obs, _ = venv.reset(seed=[m["seed"]]); info = S.apply_cf(le, cf)
    names = ["alphabet_soup_1", info.get("distractor") or "butter_1"]
    p0 = {n: S.obj_pos(le, n).round(3).tolist() for n in names}
    for a in acts:
        if cf == "cf_remove": S.set_obj_pose(le, "alphabet_soup_1", np.array([5., 5., -5.]))
        venv.step(np.asarray(a, dtype=np.float32)[None])
    p1 = {n: S.obj_pos(le, n).round(3).tolist() for n in names}
    basket = [k for k in le._env.env.objects_dict if "basket" in k]
    print(cf, "start", p0, "end", p1, "basket", {b: S.obj_pos(le, b).round(3).tolist() for b in basket},
          "other_satisfies", S.other_object_satisfies_goal(le), "goal", S.goal_predicates(le), "check_success", bool(le._env.check_success()))
