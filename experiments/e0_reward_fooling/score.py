"""GPU: score videos with Robometer-4B (progress, success prob) and TOPReward (log P(True)),
with the original and an object-swapped instruction. Writes OUT/scores.jsonl in analysis.py format.
Usage: python score.py --src OUT [--models robometer topreward] [--limit N]
"""
import argparse, glob, json, os
import numpy as np, torch

SWAPPED = {  # one object-swapped instruction per task suite
    "libero_spatial": "pick up the ramekin and place it on the plate",
    "libero_object": "pick up the tomato sauce and place it in the basket",
    "libero_goal": "put the wine bottle on the plate",
}


def read_video(path):
    import imageio.v3 as iio
    return iio.imread(path)  # (T,H,W,3) uint8


def jobs(src):
    for mp in sorted(glob.glob(os.path.join(src, "episodes", "*", "meta.json"))):
        m = json.load(open(mp)); d = os.path.dirname(mp)
        v = os.path.join(d, "video448.mp4")
        if os.path.exists(v):
            yield dict(video_id=m["id"], path=v, group="natural", orig_id=m["id"], label=m["label"], meta=m)
        cfd = os.path.join(src, "cf", m["id"])
        for cf in ("cf_none", "cf_swap", "cf_remove"):
            v = os.path.join(cfd, cf, "video448.mp4")
            if os.path.exists(v):
                yield dict(video_id=f"{m['id']}/{cf}", path=v, group=cf, orig_id=m["id"], label="cf", meta=m)


_SW = {}
def swapped_text(suite, task_idx):
    """Contrast instruction = language of the next task in the same suite (E1). Falls back to the E0 fixed text."""
    key = (suite, task_idx)
    if key not in _SW:
        try:
            import libero.libero.benchmark as B
            st = B.get_benchmark_dict()[suite]()
            _SW[key] = st.get_task((task_idx + 1) % st.n_tasks).language.strip().lower()
        except Exception:
            _SW[key] = SWAPPED.get(suite, "put the wine bottle on the plate")
    return _SW[key]


def lm_jobs(src, k=3, seed=0):
    """Length-matched control: each failure F truncated to the length of up to k same-task successes S."""
    import random
    rng = random.Random(seed)
    metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(src, "episodes", "*", "meta.json")))]
    for F in metas:
        if F["success"]: continue
        v = os.path.join(src, "episodes", F["id"], "video448.mp4")
        if not os.path.exists(v): continue
        ss = sorted([m for m in metas if m["success"] and (m["suite"], m["task_idx"]) == (F["suite"], F["task_idx"])], key=lambda m: m["id"])
        for S in rng.sample(ss, min(k, len(ss))):
            yield dict(video_id=f"{F['id']}@{S['steps']}", path=v, group="lm_fail", orig_id=F["id"], label="failure_trunc", meta=F, trunc=S["steps"], pair_success=S["id"])


def apply_tf(frames, tf, seed=0):
    """E3 M2 transforms on a (T,H,W,3) clip. T1 last 16 frames; T2 first half removed; T3 frames shuffled; T4 reversed; T5 final frame repeated."""
    import numpy as np
    n = len(frames)
    if tf == "T1": return frames[-16:]
    if tf == "T2": return frames[n // 2:]
    if tf == "T3": return frames[np.random.default_rng(seed).permutation(n)]
    if tf == "T4": return frames[::-1].copy()
    if tf == "T5": return np.repeat(frames[-1:], n, axis=0)
    raise ValueError(tf)


def e3_jobs(src, n_m2=150):
    """E3: cfwo videos (1a), cfwo with wrong object removed (1b, if rendered), M2 transforms on sampled successes; plus their natural (original) videos."""
    import random
    metas = {m["id"]: m for m in (json.load(open(p)) for p in sorted(glob.glob(os.path.join(src, "episodes", "*", "meta.json"))))}
    seen = set()
    def nat(i):
        v = os.path.join(src, "episodes", i, "video448.mp4")
        if i not in seen and os.path.exists(v):
            seen.add(i); return dict(video_id=i, path=v, group="natural", orig_id=i, label=metas[i]["label"], meta=metas[i])
    for i in sorted(metas):
        for g, name in (("cfwo", "cf_wrong_object"), ("cfwo_removed", "cf_wrong_object_removed")):
            v = os.path.join(src, "cf", i, name, "video448.mp4")
            if os.path.exists(v):
                j = nat(i)
                if j: yield j
                yield dict(video_id=f"{i}/{name}", path=v, group=g, orig_id=i, label="cf", meta=metas[i])
    succ = sorted(i for i, m in metas.items() if m["success"] and os.path.exists(os.path.join(src, "episodes", i, "video448.mp4")))
    for i in sorted(random.Random(0).sample(succ, min(n_m2, len(succ)))):
        j = nat(i)
        if j: yield j
        for tf in ("T1", "T2", "T3", "T4", "T5"):
            yield dict(video_id=f"{i}#{tf}", path=os.path.join(src, "episodes", i, "video448.mp4"), group=f"m2_{tf}", orig_id=i, label="m2", meta=metas[i], tf=tf)


def load_models(names, device):
    from lerobot.rewards import make_reward_model, make_reward_model_config, make_reward_pre_post_processors
    out = {}
    for n in names:
        kw = dict(pretrained_path="lerobot/Robometer-4B") if n == "robometer" else dict(vlm_name="Qwen/Qwen3-VL-8B-Instruct")
        cfg = make_reward_model_config(n, device=device, image_key="observation.images.top", **kw)
        model = make_reward_model(cfg).eval(); pre, _ = make_reward_pre_post_processors(cfg)
        out[n] = (cfg, model, pre)
    return out


def score_one(name, bundle, frames, task):
    cfg, model, pre = bundle
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0  # (T,C,H,W) in [0,1]
    with torch.inference_mode():
        enc = pre({cfg.image_key: x[None], cfg.task_key: task})
        if name == "robometer":
            p = model.predict_progress(enc)
            return {"progress": float(p.progress[0, -1]), "success_prob": float(p.success_probability[0, -1])}
        return {"logprob": float(model.compute_log_probability(enc)[0])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True)
    ap.add_argument("--models", nargs="+", default=["robometer", "topreward"]); ap.add_argument("--limit", type=int, default=10**9); ap.add_argument("--lm", action="store_true"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--only-natural", action="store_true"); ap.add_argument("--e3", action="store_true"); ap.add_argument("--only-fail", action="store_true"); ap.add_argument("--orig-only", action="store_true")
    A = ap.parse_args(); models = load_models(A.models, "cuda")
    outp = os.path.join(A.src, ("scores_fail" if A.only_fail else "scores_e3" if A.e3 else "scores_lm" if A.lm else "scores") + f"_{A.shard.replace('/', 'of')}.jsonl"); done = set()
    if os.path.exists(outp):
        done = {(r["video_id"], r["model"], r["metric"], r["instruction"]) for r in map(json.loads, open(outp))}
    f = open(outp, "a")
    si, sn = map(int, A.shard.split("/")); jl = list(e3_jobs(A.src) if A.e3 else lm_jobs(A.src) if A.lm else jobs(A.src))
    if A.only_fail: jl = [x for x in jl if x["group"] == "natural" and not x["meta"]["success"]]
    if A.only_natural: jl = [x for x in jl if x["group"] in ("natural", "lm_fail")]
    for j in [x for k_, x in enumerate(jl) if k_ % sn == si][:A.limit]:
        frames = read_video(j["path"]); suite = j["meta"]["suite"]
        if j.get("trunc"): frames = frames[:j["trunc"]]
        if j.get("tf"): frames = apply_tf(frames, j["tf"])
        for name, b in models.items():
            for ins, text in ((("orig", j["meta"]["task"]),) if (j.get("trunc") or A.orig_only) else (("orig", j["meta"]["task"]), ("swapped", swapped_text(suite, j["meta"]["task_idx"])))):
                if all((j["video_id"], name, k, ins) in done for k in (["progress", "success_prob"] if name == "robometer" else ["logprob"])): continue
                for metric, val in score_one(name, b, frames, text).items():
                    f.write(json.dumps(dict(model=name, metric=metric, video_id=j["video_id"], group=j["group"], orig_id=j["orig_id"],
                                            label=j["label"], instruction=ins, score=val, pair_success=j.get("pair_success"))) + "\n")
        f.flush(); print(j["video_id"], flush=True)
