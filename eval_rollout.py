import os
import json
import numpy as np
import torch

from usv_gnn_il.usv_gnn_il.envs.leader_follower_env import LeaderFollowerUSVEnv, rot
from usv_gnn_il.usv_gnn_il.gnn.graph_builder import build_graph_from_obs
from usv_gnn_il.usv_gnn_il.rl.actor_critic import ActorCriticGNN
from usv_gnn_il.usv_gnn_il.data.generate_expert import HeuristicExpert


def pick_device(device="cuda"):
    if isinstance(device, str):
        device = device.lower()
    if device in ("cuda", "gpu"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def compute_final_error_from_obs(obs):
    p = np.asarray(obs["p"], dtype=np.float32)
    goals = np.asarray(obs["goals"], dtype=np.float32)
    return float(np.linalg.norm(p - goals, axis=1).mean())


def get_k_control_train_aligned(ep_1based: int, env_n: int) -> int:
    """
    与 train_gail_single_random_ci.py 对齐的 K curriculum
    """
    if ep_1based <= 150:
        return min(env_n, 2)
    elif ep_1based <= 300:
        return min(env_n, 3)
    elif ep_1based <= 450:
        return min(env_n, 4)
    else:
        return env_n


def load_eval_policy(ac, ckpt_path, device):
    sd = torch.load(ckpt_path, map_location=device)

    if isinstance(sd, dict) and "model" in sd:
        ac.actor.load_state_dict(sd["model"], strict=True)
        return "model"

    if isinstance(sd, dict) and "actor_critic" in sd:
        ac.load_state_dict(sd["actor_critic"], strict=True)
        return "actor_critic"

    if isinstance(sd, dict):
        try:
            ac.actor.load_state_dict(sd, strict=True)
            return "raw_actor_state_dict"
        except RuntimeError:
            pass

        try:
            ac.load_state_dict(sd, strict=True)
            return "raw_actor_critic_state_dict"
        except RuntimeError:
            pass

    raise RuntimeError(
        f"Unsupported checkpoint format: {ckpt_path}. "
        "Expected {'model': ...}, {'actor_critic': ...}, a raw actor state_dict, "
        "or a raw ActorCritic state_dict."
    )


def resolve_eval_ckpt_path(ckpt_path):
    if os.path.exists(ckpt_path):
        return ckpt_path

    dirname = os.path.dirname(ckpt_path)
    basename = os.path.basename(ckpt_path)
    if basename == "policy_best.pt":
        fallback = os.path.join(dirname, "ckpt_best.pt")
        if os.path.exists(fallback):
            return fallback

    raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")


def _nearest_neighbor_stats(p, v, psi, i):
    """
    p: (N,2) v:(N,) psi:(N,)
    return: dict for controlled agent i:
      d_min, j_min, v_close, rel_bearing (rad, in i body frame)
    """
    rij = p[None, :, :] - p[:, None, :]  # (N,N,2) p[j]-p[i]
    D = np.linalg.norm(rij, axis=-1)  # (N,N)
    np.fill_diagonal(D, np.inf)

    j = int(np.argmin(D[i]))
    dmin = float(D[i, j])
    r = (p[j] - p[i]).astype(np.float64)
    if dmin < 1e-8:
        dmin = 0.0

    vi = np.array([v[i] * np.cos(psi[i]), v[i] * np.sin(psi[i])], dtype=np.float64)
    vj = np.array([v[j] * np.cos(psi[j]), v[j] * np.sin(psi[j])], dtype=np.float64)
    vrel = (vi - vj)

    if np.linalg.norm(r) < 1e-8:
        v_close = 0.0
        rel_bearing = 0.0
    else:
        r_hat = r / (np.linalg.norm(r) + 1e-12)
        v_close = float(-np.dot(vrel, r_hat))

        Rwi = rot(-psi[i])  # world -> i body
        r_i = Rwi @ r
        rel_bearing = float(np.arctan2(r_i[1], r_i[0]))

    return dict(d_min=dmin, j_min=j, v_close=v_close, rel_bearing=rel_bearing)


@torch.no_grad()
def rollout(
    env,
    model,
    device,
    graph_k=3,
    idx=None,
    full_control=False,
    debug_first_episode=False,
):
    obs = env.reset()
    done = False
    expert = HeuristicExpert(env)

    traj_stats = {"d_min": [], "v_close": [], "rel_bearing": []}

    step_i = 0
    ep_return = 0.0
    last_info = None
    last_obs = obs

    idx = np.asarray(idx, dtype=np.int64)
    assert idx.ndim == 1 and idx.size >= 1
    idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)

    while not done:
        p = obs["p"]
        v = obs["v"]
        psi = obs["psi"]

        nn_list = [_nearest_neighbor_stats(p, v, psi, int(i)) for i in idx.tolist()]
        dmins = np.array([nn["d_min"] for nn in nn_list], dtype=np.float32)
        vcls = np.array([nn["v_close"] for nn in nn_list], dtype=np.float32)

        k_dmin = int(np.argmin(dmins))
        k_vc = int(np.argmax(vcls))

        d_min_step = float(dmins[k_dmin])
        v_close_step = float(vcls[k_vc])
        rel_bearing_step = float(nn_list[k_dmin]["rel_bearing"])

        traj_stats["d_min"].append(d_min_step)
        traj_stats["v_close"].append(v_close_step)
        traj_stats["rel_bearing"].append(rel_bearing_step)

        x, edge_index, edge_attr = build_graph_from_obs(obs, k=graph_k)
        x = x.to(device)
        edge_index = edge_index.to(device)
        if edge_attr is not None:
            edge_attr = edge_attr.to(device)

        a_k, _, _, _, _ = model.act_multi(
            x, edge_index, edge_attr, idx=idx_t, deterministic=True
        )
        a_k_np = a_k.detach().cpu().numpy().astype(np.float32)

        if full_control:
            # 所有 agent 都必须由 policy 控制
            act = a_k_np
        else:
            # hybrid control
            act = np.asarray(expert.act(obs), dtype=np.float32)
            act[idx] = a_k_np

        obs, r, done, info = env.step(act)
        ep_return += float(r)

        last_info = info
        last_obs = obs
        step_i += 1

        if debug_first_episode and (step_i <= 5 or done):
            p2 = obs["p"]
            print(f"[dbg] step={step_i} done={done} info={info} idx={idx.tolist()} full_control={full_control}")
            print(
                f"[dbg] pos min/max x=({p2[:, 0].min():.2f},{p2[:, 0].max():.2f}) "
                f"y=({p2[:, 1].min():.2f},{p2[:, 1].max():.2f})"
            )

    tail = 20
    d_tail = np.array(traj_stats["d_min"][-tail:], dtype=np.float32)
    vc_tail = np.array(traj_stats["v_close"][-tail:], dtype=np.float32)
    rb_tail = np.array(traj_stats["rel_bearing"][-tail:], dtype=np.float32)

    ep_extra = {
        "steps": int(step_i),
        "return": float(ep_return),
        "idx": idx.tolist(),
        "K": int(len(idx)),
        "full_control": bool(full_control),
        "final_error": compute_final_error_from_obs(last_obs),
        "d_min_min": float(np.min(traj_stats["d_min"])) if len(traj_stats["d_min"]) else None,
        "d_min_tail_mean": float(np.mean(d_tail)) if len(d_tail) else None,
        "v_close_tail_mean": float(np.mean(vc_tail)) if len(vc_tail) else None,
        "rel_bearing_tail_mean": float(np.mean(rb_tail)) if len(rb_tail) else None,
        "rel_bearing_tail_abs_mean": float(np.mean(np.abs(rb_tail))) if len(rb_tail) else None,
    }
    return last_info, ep_extra


def _aggregate(infos, extras):
    success_any = np.mean([
        s["arrived"] and (not s["collided"]) and (not s["out_of_bounds"])
        for s in infos
    ]) if len(infos) else 0.0
    collision_any = np.mean([s["collided"] for s in infos]) if len(infos) else 0.0
    out_any = np.mean([s["out_of_bounds"] for s in infos]) if len(infos) else 0.0
    timeout_any = np.mean([s["timeout"] for s in infos]) if len(infos) else 0.0

    collision_ctrl_flags = []
    for s, e in zip(infos, extras):
        idx = set(e.get("idx", []))
        col_ids = set(s.get("collision_ids", []))
        collision_ctrl_flags.append(len(idx & col_ids) > 0)

    collision_controlled = float(np.mean(collision_ctrl_flags)) if len(collision_ctrl_flags) else 0.0

    steps = [e["steps"] for e in extras if e.get("steps") is not None]
    final_errors = [e["final_error"] for e in extras if e.get("final_error") is not None]
    returns = [e["return"] for e in extras if e.get("return") is not None]

    return dict(
        success=float(success_any),
        collision_any=float(collision_any),
        collision_controlled=float(collision_controlled),
        out=float(out_any),
        timeout=float(timeout_any),
        avg_ep_len=float(np.mean(steps)) if len(steps) else None,
        avg_final_error=float(np.mean(final_errors)) if len(final_errors) else None,
        avg_return=float(np.mean(returns)) if len(returns) else None,
    )


def _aggregate_by_k(infos, extras):
    buckets = {}
    for s, e in zip(infos, extras):
        K = int(e.get("K", len(e.get("idx", []))))
        key = f"K={K}"
        buckets.setdefault(key, {"infos": [], "extras": []})
        buckets[key]["infos"].append(s)
        buckets[key]["extras"].append(e)

    out = {}
    for key, pack in buckets.items():
        agg = _aggregate(pack["infos"], pack["extras"])
        agg["episodes"] = len(pack["infos"])

        dmin_min = [ex["d_min_min"] for ex in pack["extras"] if ex.get("d_min_min") is not None]
        vclose_tail = [ex["v_close_tail_mean"] for ex in pack["extras"] if ex.get("v_close_tail_mean") is not None]
        rb_abs_tail = [ex["rel_bearing_tail_abs_mean"] for ex in pack["extras"] if ex.get("rel_bearing_tail_abs_mean") is not None]

        agg.update({
            "d_min_min_mean": float(np.mean(dmin_min)) if len(dmin_min) else None,
            "v_close_tail_mean": float(np.mean(vclose_tail)) if len(vclose_tail) else None,
            "rel_bearing_tail_abs_mean": float(np.mean(rb_abs_tail)) if len(rb_abs_tail) else None,
        })
        out[key] = agg
    return out


def _aggregate_by_ci(infos, extras):
    buckets = {}
    for s, e in zip(infos, extras):
        ci = int(e.get("ci", -1))
        key = str(ci)
        buckets.setdefault(key, {"infos": [], "extras": []})
        buckets[key]["infos"].append(s)
        buckets[key]["extras"].append(e)

    out = {}
    for key, pack in buckets.items():
        agg = _aggregate(pack["infos"], pack["extras"])
        agg["episodes"] = len(pack["infos"])

        dmin_min = [ex["d_min_min"] for ex in pack["extras"] if ex.get("d_min_min") is not None]
        vclose_tail = [ex["v_close_tail_mean"] for ex in pack["extras"] if ex.get("v_close_tail_mean") is not None]
        rb_abs_tail = [ex["rel_bearing_tail_abs_mean"] for ex in pack["extras"] if ex.get("rel_bearing_tail_abs_mean") is not None]

        agg.update({
            "d_min_min_mean": float(np.mean(dmin_min)) if len(dmin_min) else None,
            "v_close_tail_mean": float(np.mean(vclose_tail)) if len(vclose_tail) else None,
            "rel_bearing_tail_abs_mean": float(np.mean(rb_abs_tail)) if len(rb_abs_tail) else None,
        })

        out[key] = {
            "overall": agg,
            "by_k": _aggregate_by_k(pack["infos"], pack["extras"]),
        }
    return out


def main(
    ckpt="D:/PythonProject7/usv_gnn_il/usv_gnn_il/train/runs/gail_single_random_ci_v7_select_collision/policy_best.pt",
    episodes=500,
    N=5,
    seed=123,
    device="cuda",
    control_index="all",
    graph_k=3,
    out_json="runs/\eval/eval_full_control_v7.json",
    shared_policy=True,
    force_k=None,
    full_control=True,
    use_train_schedule=True,
):
    device = pick_device(device)
    print("using device:", device)

    ckpt_resolved = resolve_eval_ckpt_path(ckpt)

    out_dir = os.path.dirname(out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    control_list = list(range(N)) if (control_index == "all" or control_index is None) else [int(control_index)]

    # 只加载一次模型
    env0 = LeaderFollowerUSVEnv(N=N, max_steps=800, seed=seed)
    ac = ActorCriticGNN(env0, node_dim=6, edge_dim=5, hidden=128, layers=2).to(device)
    load_fmt = load_eval_policy(ac, ckpt_resolved, device)
    ac.eval()
    print("loaded checkpoint:", ckpt_resolved)
    print("loaded checkpoint format:", load_fmt)

    results = {
        "meta": {
            "ckpt": ckpt,
            "ckpt_resolved": ckpt_resolved,
            "episodes": int(episodes),
            "N": int(N),
            "seed": int(seed),
            "device": str(device),
            "graph_k": int(graph_k),
            "control_index": control_index,
            "shared_policy": bool(shared_policy),
            "force_k": None if (force_k is None) else int(force_k),
            "full_control": bool(full_control),
            "use_train_schedule": bool(use_train_schedule),
        },
        "overall": None,
        "by_ci": {},
        "by_k_global": None,
    }

    all_infos = []
    all_extras = []

    if full_control:
        # full-control 模式下，不区分 ci；每个 episode 只跑一次
        infos = []
        extras = []

        for ep in range(int(episodes)):
            env = LeaderFollowerUSVEnv(N=N, max_steps=800, seed=int(seed + ep))

            if force_k is not None:
                k_control = int(force_k)
            elif use_train_schedule:
                k_control = get_k_control_train_aligned(ep + 1, N)
            else:
                k_control = N

            # full-control 必须控制所有 agent
            idx = np.arange(N, dtype=np.int64)

            info, extra = rollout(
                env,
                ac,
                device=device,
                graph_k=graph_k,
                idx=idx,
                full_control=True,
                debug_first_episode=(ep == 0),
            )

            extra["ci"] = -1
            extra["seed_ep"] = int(seed + ep)
            extra["K"] = int(len(idx))

            print(
                f"[eval-full] ep={ep} K={len(idx)} idx={idx.tolist()} "
                f"return={extra['return']:.3f} steps={extra['steps']} "
                f"final_err={extra['final_error']:.4f}"
            )

            infos.append(info)
            extras.append(extra)
            all_infos.append(info)
            all_extras.append(extra)

        results["overall"] = _aggregate(infos, extras)
        results["by_k_global"] = _aggregate_by_k(all_infos, all_extras)

    else:
        # hybrid 模式，保留 ci 分析
        for ci in control_list:
            infos = []
            extras = []

            for ep in range(int(episodes)):
                env = LeaderFollowerUSVEnv(N=N, max_steps=800, seed=int(seed + ep))

                if force_k is not None:
                    k_control = int(force_k)
                elif use_train_schedule:
                    k_control = get_k_control_train_aligned(ep + 1, N)
                else:
                    k_control = 1

                if not shared_policy:
                    k_control = 1

                k_control = max(1, min(int(k_control), N))

                rng = np.random.RandomState(int(seed + ep) * 1000 + int(ci))
                others = [j for j in range(N) if j != int(ci)]
                take = max(0, k_control - 1)
                pick = rng.choice(others, size=take, replace=False).tolist() if take > 0 else []
                idx = np.array([int(ci)] + pick, dtype=np.int64)

                info, extra = rollout(
                    env,
                    ac,
                    device=device,
                    graph_k=graph_k,
                    idx=idx,
                    full_control=False,
                    debug_first_episode=(ep == 0 and ci == control_list[0]),
                )

                extra["shared_policy"] = bool(shared_policy)
                extra["K"] = int(len(idx))
                extra["ci"] = int(ci)
                extra["seed_ep"] = int(seed + ep)

                print(
                    f"[eval-hybrid] ci={ci} ep={ep} K={len(idx)} idx={idx.tolist()} "
                    f"return={extra['return']:.3f} steps={extra['steps']} "
                    f"final_err={extra['final_error']:.4f}"
                )

                infos.append(info)
                extras.append(extra)
                all_infos.append(info)
                all_extras.append(extra)

            agg = _aggregate(infos, extras)

            dmin_min = [e["d_min_min"] for e in extras if e.get("d_min_min") is not None]
            vclose_tail = [e["v_close_tail_mean"] for e in extras if e.get("v_close_tail_mean") is not None]
            rb_abs_tail = [e["rel_bearing_tail_abs_mean"] for e in extras if e.get("rel_bearing_tail_abs_mean") is not None]

            agg.update({
                "episodes": int(episodes),
                "d_min_min_mean": float(np.mean(dmin_min)) if len(dmin_min) else None,
                "v_close_tail_mean": float(np.mean(vclose_tail)) if len(vclose_tail) else None,
                "rel_bearing_tail_abs_mean": float(np.mean(rb_abs_tail)) if len(rb_abs_tail) else None,
            })

            results["by_ci"][str(ci)] = {
                "overall": agg,
                "by_k": _aggregate_by_k(infos, extras),
            }

            print(
                f"[eval-hybrid] ci={ci} "
                f"success={agg['success']:.3f} "
                f"collision_any={agg['collision_any']:.3f} "
                f"collision_ctrl={agg['collision_controlled']:.3f} "
                f"out={agg['out']:.3f} timeout={agg['timeout']:.3f} "
                f"avg_ep_len={agg['avg_ep_len']:.1f} "
                f"final_err={agg['avg_final_error']:.4f}"
            )

        results["overall"] = _aggregate(all_infos, all_extras)
        results["by_ci"] = _aggregate_by_ci(all_infos, all_extras)
        results["by_k_global"] = _aggregate_by_k(all_infos, all_extras)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("saved:", out_json)

    if results["overall"] is not None:
        ov = results["overall"]
        print(
            "[overall] "
            f"success={ov['success']:.3f} "
            f"collision_any={ov['collision_any']:.3f} "
            f"collision_ctrl={ov['collision_controlled']:.3f} "
            f"out={ov['out']:.3f} timeout={ov['timeout']:.3f} "
            f"avg_ep_len={ov['avg_ep_len']:.1f} "
            f"final_err={ov['avg_final_error']:.4f}"
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="D:/PythonProject7/usv_gnn_il/usv_gnn_il/train/runs/gail_single_random_ci_v7b_earlystop/policy_best.pt")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--N", type=int, default=5)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--control_index", type=str, default="2")
    p.add_argument("--graph_k", type=int, default=3)
    p.add_argument("--out_json", type=str, default="runs/\eval/eval_full_control_v7.json")

    p.add_argument("--shared_policy", dest="shared_policy", action="store_true")
    p.add_argument("--no_shared_policy", dest="shared_policy", action="store_false")
    p.set_defaults(shared_policy=True)

    p.add_argument("--force_k", type=int, default=2)

    p.add_argument("--full_control", dest="full_control", action="store_true")
    p.add_argument("--no_full_control", dest="full_control", action="store_false")
    p.set_defaults(full_control=None)

    p.add_argument("--no_train_schedule", action="store_true")

    args = p.parse_args()

    use_train_schedule = not args.no_train_schedule

    kwargs = vars(args)
    kwargs.pop("no_train_schedule", None)
    kwargs["use_train_schedule"] = use_train_schedule

    print("[ARGS]", kwargs)

    main(**kwargs)

