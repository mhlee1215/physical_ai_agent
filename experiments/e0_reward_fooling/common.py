"""Shared constants/helpers for E0. Pure python at import time (heavy deps imported lazily)."""
import json, os
import numpy as np

# (suite, instruction text to select the task by language; falls back to index 0)
TASKS = [
    ("libero_spatial", "pick up the black bowl between the plate and the ramekin and place it on the plate"),
    ("libero_object", "pick up the alphabet soup and place it in the basket"),
    ("libero_goal", "put the bowl on the plate"),
]
N_INIT = 20
SEEDS = [0, 1]
POLICY = "HuggingFaceVLA/smolvla_libero"
LABELS = ("success", "wrong_object", "no_effect", "other")
NO_EFFECT_DISP_M = 0.02   # target object moved less than 2 cm -> "no effect"


def classify(success: bool, other_object_satisfies_goal: bool, target_disp_m: float) -> str:
    """Outcome label from simulator state (BDDL goal predicates)."""
    if success:
        return "success"
    if other_object_satisfies_goal:
        return "wrong_object"
    if target_disp_m < NO_EFFECT_DISP_M:
        return "no_effect"
    return "other"


def joint_rmse(a, b) -> float:
    """RMSE over time and joints between two (T, J) trajectories; compares the common prefix."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b))
    return float(np.sqrt(np.mean((a[:n] - b[:n]) ** 2)))


def ep_id(suite, task_idx, init_idx, seed):
    return f"{suite}_t{task_idx}_i{init_idx:02d}_s{seed}"


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def pick_task(suite_obj, text):
    for i in range(suite_obj.n_tasks):
        if suite_obj.get_task(i).language.strip().lower() == text:
            return i
    return 0


def save_video(path, frames, fps=20):
    import imageio
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.mimwrite(path, list(frames), fps=fps, codec="libx264", quality=8)


def resize_frames(frames, size):
    import cv2
    return np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in frames])
