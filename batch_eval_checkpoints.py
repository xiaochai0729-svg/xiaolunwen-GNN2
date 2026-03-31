import os, re, glob
import numpy as np
import torch

from usv_gnn_il.usv_gnn_il.envs.leader_follower_env import LeaderFollowerUSVEnv
from usv_gnn_il.usv_gnn_il.rl.actor_critic import ActorCriticGNN
from usv_gnn_il.usv_gnn_il.train.eval_rollout import rollout, pick_device


def _load_actor_from_policy_ckpt(ac: ActorCriticGNN, ckpt_path: str, device):
    sd = torch.load(ckpt_path, map_location=device)
    if "model" not in sd:
        raise KeyError(f"{ckpt_path} does not look like a policy ckpt (missing key 'model').")
    ac.actor.load_state_dict(sd["model"], strict=True)
    ac.eval()
    return ac


def eval_one_ckpt(ckpt_path, episodes=20, N=6, seed=123, device="cuda", control_index="all", k=3):
    device = pick_device(device)
    control_list = list(range(N)) if (control_index in ("all", None)) else [int(control_index)]

    # build once, reuse weights
    dummy_env = LeaderFollowerUSVEnv(N=N, seed=seed)
    ac = ActorCriticGNN(dummy_env, node_dim=6, edge_dim=5, hidden=128, layers=2).to(device)
    _load_actor_from_policy_ckpt(ac, ckpt_path, device)

    all_returns = []
    for ci in control_list:
        for ep in range(int(episodes)):
            env = LeaderFollowerUSVEnv(N=N, seed=int(seed + ep))
            info, extra = rollout(env, ac, device=device, k=k, control_index=ci, debug_first_episode=False)
            all_returns.append(extra["return"])

    return float(np.mean(all_returns)), float(np.std(all_returns)), int(len(all_returns))


def main(
    runs_dir=r"D:\PythonProject7\usv_gnn_il\usv_gnn_il\train\runs\gail_single_random_ci",
    episodes=20,
    N=6,
    seed=123,
    device="cuda",
    control_index="all",
    k=3,
    topk=10,
):
    # 只评估“policy_*.pt”（已经是导出的 policy）
    ckpts = []
    ckpts += sorted(glob.glob(os.path.join(runs_dir, "policy_*.pt")))

    if len(ckpts) == 0:
        raise FileNotFoundError(f"No policy_*.pt found in: {runs_dir}\n"
                                f"Tip: export from ckpt_*.pt first (need model['actor_critic'] -> policy['model']).")

    rows = []
    for p in ckpts:
        mean_r, std_r, n = eval_one_ckpt(
            p, episodes=episodes, N=N, seed=seed, device=device, control_index=control_index, k=k
        )
        rows.append((mean_r, std_r, n, p))
        print(f"[batch-eval] {os.path.basename(p):20s}  return_mean={mean_r:9.3f}  return_std={std_r:9.3f}  n={n}")

    rows.sort(key=lambda x: x[0], reverse=True)

    print("\n=== ranked by return_mean (desc) ===")
    for i, (m, s, n, p) in enumerate(rows[:topk], 1):
        print(f"{i:2d}. {os.path.basename(p):20s}  mean={m:9.3f}  std={s:9.3f}  n={n}")

    print("\nbest:", rows[0][3])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", type=str, default=r"D:\PythonProject7\usv_gnn_il\usv_gnn_il\train\runs\gail_single_random_ci")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--N", type=int, default=6)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--control_index", type=str, default="all")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()
    main(**vars(args))
