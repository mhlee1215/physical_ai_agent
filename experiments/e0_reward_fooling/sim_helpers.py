"""LIBERO/robosuite state helpers (need libero installed; used on the pod)."""
import numpy as np
from common import classify


def inner(le):
    """LiberoEnv -> robosuite OffScreenRenderEnv-like object."""
    return le._env


def robot_joints(le):
    e = inner(le).env
    r = e.robots[0]
    return np.array(e.sim.data.qpos[r._ref_joint_pos_indexes], dtype=float)


def goal_predicates(le):
    return inner(le).env.parsed_problem["goal_state"]  # e.g. ["On", "akita_black_bowl_1", "plate_1"]


def trackable(le, name):
    return name in inner(le).env.obj_body_id


def target_name(le):
    """First goal-predicate argument that is a tracked object body; falls back to the first argument (e.g. a drawer region)."""
    for pred in goal_predicates(le):
        for a in pred[1:]:
            if trackable(le, a): return a
    return goal_predicates(le)[0][1]


def obj_pos(le, name):
    e = inner(le).env
    if name not in e.obj_body_id: return np.full(3, np.nan)  # articulated/region targets (drawer, stove): displacement unknown
    return np.array(e.sim.data.body_xpos[e.obj_body_id[name]], dtype=float)


def movable_objects(le):
    e = inner(le).env
    return [n for n in e.objects_dict.keys()]


def goal_satisfiers(le):
    """Set of non-target objects that satisfy the goal relation (op, X, ref) right now."""
    from libero.libero.envs.predicates import eval_predicate_fn
    e = inner(le).env
    sts = e.object_states_dict
    out = set()
    for pred in goal_predicates(le):
        op, args = pred[0], pred[1:]
        if len(args) < 2: continue
        tgt, ref = args[0], args[1]
        for n in movable_objects(le):
            if n == tgt or n == ref or n not in sts: continue
            try:
                if eval_predicate_fn(op, sts[n], sts[ref]): out.add(n)
            except Exception:
                pass
    return out


def label_episode(le, success, init_target_pos, init_satisfiers=frozenset()):
    """wrong_object only if another object newly satisfies the goal relation (False at start -> True at end)."""
    disp = float(np.linalg.norm(obj_pos(le, target_name(le)) - init_target_pos))
    newly = goal_satisfiers(le) - set(init_satisfiers)
    return classify(bool(success), bool(newly), disp), disp


def set_obj_pose(le, name, pos, quat=None):
    e = inner(le).env
    jn = e.objects_dict[name].joints[0]
    q = e.sim.data.get_joint_qpos(jn).copy()
    q[:3] = pos
    if quat is not None: q[3:7] = quat
    e.sim.data.set_joint_qpos(jn, q)
    e.sim.forward()


def get_obj_pose(le, name):
    e = inner(le).env
    return e.sim.data.get_joint_qpos(e.objects_dict[name].joints[0]).copy()


def choose_distractor(le):
    """Nearest movable non-target, non-reference object (free-jointed) to the target."""
    e = inner(le).env
    tgt = target_name(le); refs = {p[2] for p in goal_predicates(le) if len(p) > 2}
    tp = obj_pos(le, tgt); best, bd = None, 1e9
    for n, o in e.objects_dict.items():
        if n == tgt or n in refs or not getattr(o, "joints", None): continue
        d = np.linalg.norm(obj_pos(le, n) - tp)
        if d < bd: best, bd = n, d
    return best


def candidate_distractors(le):
    """Free-jointed non-target, non-reference objects ordered by distance to the target (nearest first)."""
    e = inner(le).env
    tgt = target_name(le); refs = {p[2] for p in goal_predicates(le) if len(p) > 2}
    tp = obj_pos(le, tgt)
    c = [(float(np.linalg.norm(obj_pos(le, n) - tp)), n) for n, o in e.objects_dict.items()
         if n != tgt and n not in refs and getattr(o, "joints", None)]
    return [n for _, n in sorted(c)]


def apply_cf(le, kind):
    """Modify object placement right after reset. Returns info dict (names used)."""
    tgt = target_name(le)
    if kind != "cf_none" and kind != "cf_noop_write" and (not trackable(le, tgt) or tgt not in inner(le).env.objects_dict):
        return {"target": tgt, "skipped": "target not a movable tracked object"}
    if kind == "cf_none":
        return {"target": tgt}
    if kind == "cf_noop_write":  # control: rewrite target's own pose + forward(); should equal cf_none
        set_obj_pose(le, tgt, get_obj_pose(le, tgt)[:3]); return {"target": tgt}
    if kind == "cf_swap" or kind.startswith("cf_swapwith:"):
        d = kind.split(":", 1)[1] if ":" in kind else choose_distractor(le)
        if d is None: return {"target": tgt, "skipped": "no distractor"}
        pt, pd = get_obj_pose(le, tgt), get_obj_pose(le, d)
        set_obj_pose(le, tgt, np.array([pd[0], pd[1], pt[2] + 0.005])); set_obj_pose(le, d, np.array([pt[0], pt[1], pd[2] + 0.005]))  # swap xy, keep own height
        return {"target": tgt, "distractor": d}
    if kind == "cf_remove":
        set_obj_pose(le, tgt, np.array([5.0, 5.0, -5.0]))  # far outside the scene, out of camera view
        return {"target": tgt}
    raise ValueError(kind)
