import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from usv_gnn_il.usv_gnn_il.envs.leader_follower_env import LeaderFollowerUSVEnv
from usv_gnn_il.usv_gnn_il.data.generate_expert import HeuristicExpert
from usv_gnn_il.usv_gnn_il.gnn.graph_builder import build_graph_from_obs
from usv_gnn_il.usv_gnn_il.rl.actor_critic import ActorCriticGNN
from usv_gnn_il.usv_gnn_il.rl.discriminator import Discriminator
from usv_gnn_il.usv_gnn_il.rl.ppo_utils import compute_gae


def action_to_norm(a: torch.Tensor, delta_max: float, a_max: float) -> torch.Tensor:
    out = torch.stack([a[..., 0] / delta_max, a[..., 1] / a_max], dim=-1)
    return out.clamp(-1.0, 1.0)


def gail_reward_from_logits(logits: torch.Tensor) -> torch.Tensor:
    # r = -log(1 - sigmoid(logits)) = softplus(logits)
    return F.softplus(logits).squeeze(-1)


def load_bc_into_actor(actor: nn.Module, bc_path: str, device):
    ckpt = torch.load(bc_path, map_location=device)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = actor.load_state_dict(sd, strict=False)
    print("[BC load] missing:", missing)
    print("[BC load] unexpected:", unexpected)


@dataclass
class StepItem:
    obs: object
    idx: np.ndarray      # (K,) controlled indices
    act: np.ndarray      # (K,2) policy actions used
    logp: np.ndarray     # (K,)
    v: np.ndarray        # (K,)
    done: float
    aE: np.ndarray       # (K,2) expert actions for those idx


def compute_final_error_from_obs(obs):
    p = np.asarray(obs["p"], dtype=np.float32)
    goals = np.asarray(obs["goals"], dtype=np.float32)
    return float(np.linalg.norm(p - goals, axis=1).mean())


@torch.no_grad()
def evaluate_policy(
    ac,
    env_ctor,
    episodes,
    device,
    k_eval=None,
    base_seed=1000,
):
    """
    多 seed 评估：
    - 每个 episode 用 seed = base_seed + ep
    - success: arrived=True 且没有 collided/out_of_bounds
    - collision: info['collided']
    - final_error: mean_i ||p_i - goal_i||
    """
    success_cnt = 0
    collision_cnt = 0
    out_cnt = 0
    timeout_cnt = 0
    ep_lens = []
    final_errors = []

    for ep_i in range(episodes):
        env = env_ctor(seed=base_seed + ep_i)
        expert = HeuristicExpert(env)
        obs = env.reset()

        if k_eval is None:
            idx = np.arange(env.N, dtype=np.int64)
        else:
            k_eval_now = min(int(k_eval), env.N)
            idx = np.arange(k_eval_now, dtype=np.int64)

        idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)

        last_info = None
        last_obs = obs
        t_end = 0

        for t in range(env.max_steps):
            x, edge_index, edge_attr = build_graph_from_obs(obs, k=3)
            x = x.to(device)
            edge_index = edge_index.to(device)
            edge_attr = edge_attr.to(device) if edge_attr is not None else None

            a_k, _, _, _, _ = ac.act_multi(
                x, edge_index, edge_attr, idx=idx_t, deterministic=True
            )
            a_k_np = a_k.detach().cpu().numpy().astype(np.float32)

            if len(idx) == env.N:
                a_joint = a_k_np
            else:
                a_all_exp = np.asarray(expert.act(obs), dtype=np.float32)
                a_joint = a_all_exp.copy()
                a_joint[idx] = a_k_np

            next_obs, _, done, info = env.step(a_joint)

            last_info = info
            last_obs = next_obs
            obs = next_obs
            t_end = t + 1

            if done:
                break

        if last_info is None:
            last_info = {
                "collided": False,
                "arrived": False,
                "out_of_bounds": False,
                "timeout": True,
            }

        success = bool(last_info["arrived"]) and (not bool(last_info["collided"])) and (not bool(last_info["out_of_bounds"]))
        collision = bool(last_info["collided"])
        out_of_bounds = bool(last_info["out_of_bounds"])
        timeout = bool(last_info["timeout"])

        success_cnt += int(success)
        collision_cnt += int(collision)
        out_cnt += int(out_of_bounds)
        timeout_cnt += int(timeout)
        ep_lens.append(t_end)
        final_errors.append(compute_final_error_from_obs(last_obs))

    success_rate = success_cnt / max(episodes, 1)
    collision_rate = collision_cnt / max(episodes, 1)
    out_rate = out_cnt / max(episodes, 1)
    timeout_rate = timeout_cnt / max(episodes, 1)
    avg_ep_len = float(np.mean(ep_lens)) if len(ep_lens) > 0 else 0.0
    avg_final_error = float(np.mean(final_errors)) if len(final_errors) > 0 else 0.0

    return {
        "success_rate": success_rate,
        "collision_rate": collision_rate,
        "out_rate": out_rate,
        "timeout_rate": timeout_rate,
        "avg_ep_len": avg_ep_len,
        "avg_final_error": avg_final_error,
        "episodes": int(episodes),
        "base_seed": int(base_seed),
    }



def get_rollout_deterministic(ep: int, stochastic_after_ep: int) -> bool:
    return ep <= stochastic_after_ep


def get_bc_kl_cfg(ep: int, relax_after_ep: int):
    if ep <= relax_after_ep:
        return 0.0075, 0.40
    return 0.005, 0.60


def get_k_control(ep: int, env_n: int) -> int:
    """
    baseline curriculum:
    1~150: K=2
    151~300: K=3
    301~450: K=4
    451~end: K=N
    """
    if ep <= 150:
        return min(env_n, 2)
    elif ep <= 300:
        return min(env_n, 3)
    elif ep <= 450:
        return min(env_n, 4)
    else:
        return env_n




def compute_eval_score(stats: dict) -> float:
    """
    用于 best model 选择的综合分数。
    success 越高越好，collision 惩罚更重。
    """
    success = float(stats["success_rate"])
    collision = float(stats["collision_rate"])
    out_rate = float(stats["out_rate"])
    timeout = float(stats["timeout_rate"])
    final_error = float(stats["avg_final_error"])

    score = (
        1.00 * success
        - 0.75 * collision
        - 0.25 * out_rate
        - 0.10 * timeout
        - 0.05 * final_error
    )
    return float(score)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    # ===== config =====
    run_dir = "runs/gail_single_random_ci_v8_select_hybridk2"



    os.makedirs(run_dir, exist_ok=True)

    ckpt_last = os.path.join(run_dir, "policy_last.pt")
    ckpt_best = os.path.join(run_dir, "policy_best.pt")
    full_ckpt_best = os.path.join(run_dir, "ckpt_best.pt")
    bc_path = "runs/bc/policy_best.pt"

    total_episodes = 600

    gamma = 0.99
    lam = 0.95

    # PPO (v3 稳定化)
    actor_lr = 5e-5
    ppo_epochs = 3
    minibatch_size = 64
    clip_coef = 0.15
    vf_coef = 0.7
    ent_coef = 0.001
    max_grad_norm = 1.0

    # 稳定训练调度（更早放开）
    stochastic_after_ep = 100
    kl_relax_after_ep = 100

    # Discriminator
    d_lr = 3e-4
    d_steps = 1
    d_bce = nn.BCEWithLogitsLoss()

    # model dims
    node_dim = 6
    edge_dim = 5
    hidden = 128
    layers = 2

    # save / eval
    save_every = 50
    eval_metric_window = 50
    eval_every = 50
    eval_episodes = 50
    eval_base_seed_stage = 1000
    eval_base_seed_full = 2000
    eval_base_seed_hybrid_k2 = 3000

    # ===== env / expert =====
    env = LeaderFollowerUSVEnv(N=5, max_steps=800, seed=0)
    expert = HeuristicExpert(env)

    def make_eval_env(seed):
        return LeaderFollowerUSVEnv(N=5, max_steps=800, seed=seed)

    # ===== models =====
    ac = ActorCriticGNN(
        env, node_dim=node_dim, edge_dim=edge_dim, hidden=hidden, layers=layers
    ).to(device)
    d = Discriminator(h_dim=hidden, a_dim=2, hidden=128).to(device)

    # current trainable policy starts from BC
    load_bc_into_actor(ac.actor, bc_path, device)

    # frozen BC anchor policy
    ac_bc = ActorCriticGNN(
        env, node_dim=node_dim, edge_dim=edge_dim, hidden=hidden, layers=layers
    ).to(device)
    load_bc_into_actor(ac_bc.actor, bc_path, device)
    ac_bc.eval()
    for p in ac_bc.parameters():
        p.requires_grad_(False)

    opt_ac = torch.optim.Adam(ac.parameters(), lr=actor_lr)
    opt_d = torch.optim.Adam(d.parameters(), lr=d_lr)

    global_step = 0
    recent_returns = []

    best_score = -1e18
    best_success = -1.0
    best_collision = 1e9
    best_final_error = 1e9

    best_ep = 0
    no_improve_evals = 0
    patience_evals = 3  # 连续 3 次 eval 不提升就停
    min_ep_before_early_stop = 300

    for ep in range(1, total_episodes + 1):
        obs = env.reset()
        if ep == 450:
            for g in opt_ac.param_groups:
                g["lr"] *= 0.5
            for g in opt_d.param_groups:
                g["lr"] *= 0.5
            print(
                f"[lr-decay] ep={ep} actor_lr={opt_ac.param_groups[0]['lr']:.2e} d_lr={opt_d.param_groups[0]['lr']:.2e}")

        k_control = get_k_control(ep, env.N)
        idx = np.array(random.sample(range(env.N), k=k_control), dtype=np.int64)
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)

        rollout_deterministic = get_rollout_deterministic(ep, stochastic_after_ep)
        bc_kl_coef, bc_kl_target = get_bc_kl_cfg(ep, kl_relax_after_ep)

        traj: list[StepItem] = []
        t0 = time.time()

        # ========== rollout ==========
        for t in range(env.max_steps):
            a_all_exp = np.asarray(expert.act(obs), dtype=np.float32)
            x, edge_index, edge_attr = build_graph_from_obs(obs, k=3)

            if ep == 1 and t == 0:
                print("[sanity] x:", x.shape, x.dtype)
                print("[sanity] edge_index:", edge_index.shape, edge_index.dtype)
                print("[sanity] edge_attr:", edge_attr.shape, edge_attr.dtype)
                N = x.shape[0]
                assert x.ndim == 2 and x.shape[1] == 6, f"node_dim mismatch: {x.shape}"
                assert edge_index.ndim == 2 and edge_index.shape[0] == 2, f"edge_index shape bad: {edge_index.shape}"
                assert edge_attr.ndim == 2 and edge_attr.shape[1] == 5, f"edge_dim mismatch: {edge_attr.shape}"
                assert int(edge_index.max()) < N and int(edge_index.min()) >= 0, "edge_index has invalid node id"

            x = x.to(device)
            edge_index = edge_index.to(device)
            edge_attr = edge_attr.to(device)

            with torch.no_grad():
                a_k, logp_k, v_k, _, _ = ac.act_multi(
                    x, edge_index, edge_attr, idx=idx_t, deterministic=rollout_deterministic
                )

            a_k_np = a_k.detach().cpu().numpy().astype(np.float32)
            logp_k_np = logp_k.detach().cpu().numpy().astype(np.float32)
            v_k_np = v_k.detach().cpu().numpy().astype(np.float32)

            a_joint = a_all_exp.copy()
            a_joint[idx] = a_k_np

            next_obs, _, done, _ = env.step(a_joint)
            aE_k = a_all_exp[idx].copy().astype(np.float32)

            traj.append(
                StepItem(
                    obs=obs,
                    idx=idx.copy(),
                    act=a_k_np,
                    logp=logp_k_np,
                    v=v_k_np,
                    done=float(done),
                    aE=aE_k,
                )
            )

            obs = next_obs
            global_step += 1

            if done:
                break

        T = len(traj)
        K = len(traj[0].idx)

        # ========== compute GAIL rewards ==========
        rewards_TK = torch.zeros((T, K), device=device)
        dones_T = torch.tensor([it.done for it in traj], dtype=torch.float32, device=device)
        values_TK = torch.as_tensor(
            np.stack([it.v for it in traj], axis=0),
            dtype=torch.float32,
            device=device,
        )

        with torch.no_grad():
            for t, it in enumerate(traj):
                x, edge_index, edge_attr = build_graph_from_obs(it.obs, k=3)
                x = x.to(device)
                edge_index = edge_index.to(device)
                edge_attr = edge_attr.to(device)

                idx_step = torch.as_tensor(it.idx, dtype=torch.long, device=device)
                _, h_all = ac.actor(x, edge_index, edge_attr, return_all=True, return_h=True)
                h = h_all[idx_step]

                a_t = torch.as_tensor(it.act, dtype=torch.float32, device=device)
                a_norm = action_to_norm(a_t, env.delta_max, env.a_max)
                logits = d(h, a_norm)
                rewards_TK[t] = gail_reward_from_logits(logits)

        ep_return = float(rewards_TK.sum().item())
        recent_returns.append(ep_return)
        if len(recent_returns) > eval_metric_window:
            recent_returns.pop(0)
        avg_return = float(np.mean(recent_returns))

        # ========== update Discriminator ==========
        for _ in range(d_steps):
            h_list = []
            aP_list = []
            aE_list = []

            with torch.no_grad():
                for it in traj:
                    x, edge_index, edge_attr = build_graph_from_obs(it.obs, k=3)
                    x = x.to(device)
                    edge_index = edge_index.to(device)
                    edge_attr = edge_attr.to(device)

                    idx_step = torch.as_tensor(it.idx, dtype=torch.long, device=device)
                    _, h_all = ac.actor(x, edge_index, edge_attr, return_all=True, return_h=True)
                    h_list.append(h_all[idx_step])

            for it in traj:
                aP_list.append(torch.as_tensor(it.act, dtype=torch.float32, device=device))
                aE_list.append(torch.as_tensor(it.aE, dtype=torch.float32, device=device))

            hB = torch.cat(h_list, dim=0)
            aP = torch.cat(aP_list, dim=0)
            aE = torch.cat(aE_list, dim=0)

            logits_p = d(hB, action_to_norm(aP, env.delta_max, env.a_max))
            logits_e = d(hB, action_to_norm(aE, env.delta_max, env.a_max))

            y_p = torch.zeros_like(logits_p)
            y_e = torch.ones_like(logits_e)

            loss_d = d_bce(logits_p, y_p) + d_bce(logits_e, y_e)

            opt_d.zero_grad()
            loss_d.backward()
            nn.utils.clip_grad_norm_(d.parameters(), 1.0)
            opt_d.step()

        # ========== PPO update ==========
        adv_list = []
        ret_list = []
        for k in range(K):
            adv_k, ret_k = compute_gae(
                rewards_TK[:, k],
                values_TK[:, k],
                dones_T,
                gamma=gamma,
                lam=lam,
            )
            adv_list.append(adv_k)
            ret_list.append(ret_k)

        adv_TK = torch.stack(adv_list, dim=1)
        ret_TK = torch.stack(ret_list, dim=1)

        adv = adv_TK.reshape(-1)
        ret = ret_TK.reshape(-1)

        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        else:
            adv = adv - adv.mean()

        B = T * K

        last_loss_pi = 0.0
        last_loss_v = 0.0
        last_entropy = 0.0
        last_ratio = 1.0
        last_kl_bc = 0.0

        stop_ppo = False
        for _ in range(ppo_epochs):
            idxs = torch.randperm(B, device=device)

            for start in range(0, B, minibatch_size):
                mb = idxs[start:start + minibatch_size].tolist()
                if len(mb) == 0:
                    continue

                adv_mb = adv[mb].to(device)
                ret_mb = ret[mb].to(device)

                logp_old_list = []
                a_list = []
                for b in mb:
                    t = int(b) // K
                    k = int(b) % K
                    it = traj[t]
                    logp_old_list.append(float(it.logp[k]))
                    a_list.append(it.act[k])

                logp_old = torch.tensor(logp_old_list, dtype=torch.float32, device=device)
                a_mb = torch.as_tensor(np.asarray(a_list), dtype=torch.float32, device=device)

                def _chk(name, ten):
                    if torch.is_tensor(ten):
                        if torch.isnan(ten).any():
                            raise RuntimeError(
                                f"[NaN] {name} has NaN, shape={tuple(ten.shape)}, dtype={ten.dtype}, device={ten.device}"
                            )
                        if torch.isinf(ten).any():
                            raise RuntimeError(
                                f"[Inf] {name} has Inf, shape={tuple(ten.shape)}, dtype={ten.dtype}, device={ten.device}"
                            )

                _chk("logp_old", logp_old)
                _chk("a_mb", a_mb)
                _chk("adv_mb", adv_mb)
                _chk("ret_mb", ret_mb)

                logp_new_list = []
                logp_bc_list = []
                ent_list = []
                v_new_list = []

                for j, b in enumerate(mb):
                    t = int(b) // K
                    k = int(b) % K
                    it = traj[t]
                    agent_id = int(it.idx[k])

                    x, edge_index, edge_attr = build_graph_from_obs(it.obs, k=3)
                    x = x.to(device)
                    edge_index = edge_index.to(device)
                    edge_attr = edge_attr.to(device)

                    _chk("x", x)
                    _chk("edge_attr", edge_attr)

                    idx_one = torch.tensor([agent_id], dtype=torch.long, device=device)
                    a_one = a_mb[j:j + 1]

                    logp_i, ent_i, v_i, _, _ = ac.evaluate_actions_multi(
                        x, edge_index, edge_attr, idx=idx_one, a=a_one
                    )
                    logp_new_list.append(logp_i.squeeze(0))
                    ent_list.append(ent_i.squeeze(0))
                    v_new_list.append(v_i.squeeze(0))

                    with torch.no_grad():
                        logp_bc_i, _, _, _, _ = ac_bc.evaluate_actions_multi(
                            x, edge_index, edge_attr, idx=idx_one, a=a_one
                        )
                    logp_bc_list.append(logp_bc_i.squeeze(0))

                logp_new = torch.stack(logp_new_list, dim=0)
                logp_bc = torch.stack(logp_bc_list, dim=0)
                entropy = torch.stack(ent_list, dim=0)
                v_new = torch.stack(v_new_list, dim=0)

                ratio = torch.exp(logp_new - logp_old)
                pg1 = -adv_mb * ratio
                pg2 = -adv_mb * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                loss_pi = torch.mean(torch.max(pg1, pg2))

                loss_v = 0.5 * torch.mean((ret_mb - v_new) ** 2)
                loss_ent = -torch.mean(entropy)

                approx_kl_bc = torch.mean(logp_new - logp_bc)
                loss_kl_bc = bc_kl_coef * approx_kl_bc

                loss = loss_pi + vf_coef * loss_v + ent_coef * loss_ent + loss_kl_bc

                opt_ac.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), max_grad_norm)
                opt_ac.step()

                last_loss_pi = float(loss_pi.item())
                last_loss_v = float(loss_v.item())
                last_entropy = float(entropy.mean().item())
                last_ratio = float(ratio.mean().item())
                last_kl_bc = float(approx_kl_bc.item())

                if approx_kl_bc.item() > bc_kl_target:
                    print(
                        f"[ep {ep}] early stop PPO due to BC-KL: "
                        f"{approx_kl_bc.item():.4f} > {bc_kl_target:.4f}"
                    )
                    stop_ppo = True
                    break

            if stop_ppo:
                break

        # ========== logging ==========
        dt = time.time() - t0
        if ep % 10 == 0:
            print(
                f"[ep {ep:4d}] K={k_control} T={T:3d} "
                f"rollout_det={int(rollout_deterministic)} "
                f"kl_coef={bc_kl_coef:.4f} kl_tgt={bc_kl_target:.2f} "
                f"return={ep_return:8.3f} avg_return={avg_return:8.3f} "
                f"pi={last_loss_pi:8.4f} v={last_loss_v:8.4f} "
                f"ent={last_entropy:8.4f} ratio={last_ratio:8.4f} kl_bc={last_kl_bc:8.4f} "
                f"dt={dt:6.2f}s global_step={global_step}"
            )

        # ========== periodic save ==========
        if ep % save_every == 0:
            torch.save(
                {
                    "episode": ep,
                    "global_step": global_step,
                    "actor_critic": ac.state_dict(),
                    "discriminator": d.state_dict(),
                    "opt_ac": opt_ac.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "avg_return": avg_return,
                },
                os.path.join(run_dir, f"ckpt_ep{ep}.pt"),
            )

            torch.save(
                {
                    "model": ac.actor.state_dict(),
                    "episode": ep,
                    "avg_return": avg_return,
                    "meta": {
                        "N": int(env.N),
                        "shared_policy": True,
                        "full_control_eval": True,
                        "v3_stable": True,
                    },
                },
                ckpt_last,
            )

        # ========== periodic evaluation ==========
        if ep % eval_every == 0:
            # 当前训练阶段评估（multi-seed）
            stage_eval_stats = evaluate_policy(
                ac=ac,
                env_ctor=make_eval_env,
                episodes=eval_episodes,
                device=device,
                k_eval=k_control,
                base_seed=eval_base_seed_stage,
            )

            # full-control 评估（multi-seed）
            full_eval_stats = evaluate_policy(
                ac=ac,
                env_ctor=make_eval_env,
                episodes=eval_episodes,
                device=device,
                k_eval=env.N,
                base_seed=eval_base_seed_full,
            )

            # 固定 K=2 hybrid 评估（multi-seed）
            hybrid_k2_eval_stats = evaluate_policy(
                ac=ac,
                env_ctor=make_eval_env,
                episodes=eval_episodes,
                device=device,
                k_eval=2,
                base_seed=eval_base_seed_hybrid_k2,
            )

            stage_score = compute_eval_score(stage_eval_stats)
            full_score = compute_eval_score(full_eval_stats)
            hybrid_k2_score = compute_eval_score(hybrid_k2_eval_stats)

            # v8: hybrid-aware checkpoint selection
            selection_score = 0.4 * full_score + 0.6 * hybrid_k2_score

            print(
                f"[stage-eval ep {ep:4d}] "
                f"K_eval={k_control} "
                f"success={stage_eval_stats['success_rate']:.3f} "
                f"collision={stage_eval_stats['collision_rate']:.3f} "
                f"out={stage_eval_stats['out_rate']:.3f} "
                f"timeout={stage_eval_stats['timeout_rate']:.3f} "
                f"ep_len={stage_eval_stats['avg_ep_len']:.1f} "
                f"final_err={stage_eval_stats['avg_final_error']:.4f} "
                f"score={stage_score:.4f}"
            )

            print(
                f"[full-eval  ep {ep:4d}] "
                f"K_eval={env.N} "
                f"success={full_eval_stats['success_rate']:.3f} "
                f"collision={full_eval_stats['collision_rate']:.3f} "
                f"out={full_eval_stats['out_rate']:.3f} "
                f"timeout={full_eval_stats['timeout_rate']:.3f} "
                f"ep_len={full_eval_stats['avg_ep_len']:.1f} "
                f"final_err={full_eval_stats['avg_final_error']:.4f} "
                f"score={full_score:.4f}"
            )

            print(
                f"[hybridK2  ep {ep:4d}] "
                f"K_eval=2 "
                f"success={hybrid_k2_eval_stats['success_rate']:.3f} "
                f"collision={hybrid_k2_eval_stats['collision_rate']:.3f} "
                f"out={hybrid_k2_eval_stats['out_rate']:.3f} "
                f"timeout={hybrid_k2_eval_stats['timeout_rate']:.3f} "
                f"ep_len={hybrid_k2_eval_stats['avg_ep_len']:.1f} "
                f"final_err={hybrid_k2_eval_stats['avg_final_error']:.4f} "
                f"score={hybrid_k2_score:.4f}"
            )

            print(
                f"[select   ep {ep:4d}] "
                f"stage_score={stage_score:.4f} "
                f"full_score={full_score:.4f} "
                f"hybrid_k2_score={hybrid_k2_score:.4f} "
                f"selection_score={selection_score:.4f} "
                f"selection=0.4*full_score+0.6*hybrid_k2_score"
            )

            # best 选择的主比较对象：联合 selection_score
            # tie-break 先看 hybrid K=2，再看 full-control
            hybrid_success = hybrid_k2_eval_stats["success_rate"]
            hybrid_collision = hybrid_k2_eval_stats["collision_rate"]
            hybrid_final_error = hybrid_k2_eval_stats["avg_final_error"]

            full_success = full_eval_stats["success_rate"]
            full_collision = full_eval_stats["collision_rate"]
            full_out = full_eval_stats["out_rate"]
            full_timeout = full_eval_stats["timeout_rate"]
            full_avg_ep_len = full_eval_stats["avg_ep_len"]
            full_final_error = full_eval_stats["avg_final_error"]

            is_better = False
            if selection_score > best_score:
                is_better = True
            elif selection_score == best_score:
                if hybrid_success > best_success:
                    is_better = True
                elif hybrid_success == best_success:
                    if hybrid_collision < best_collision:
                        is_better = True
                    elif hybrid_collision == best_collision and hybrid_final_error < best_final_error:
                        is_better = True

            if is_better:
                best_score = selection_score
                best_success = hybrid_success
                best_collision = hybrid_collision
                best_final_error = hybrid_final_error
                best_ep = ep
                no_improve_evals = 0

                # 保存完整 best checkpoint
                torch.save(
                    {
                        "episode": ep,
                        "global_step": global_step,
                        "actor_critic": ac.state_dict(),
                        "discriminator": d.state_dict(),
                        "opt_ac": opt_ac.state_dict(),
                        "opt_d": opt_d.state_dict(),
                        "avg_return": avg_return,
                        "stage_eval": stage_eval_stats,
                        "full_eval": full_eval_stats,
                        "hybrid_k2_eval": hybrid_k2_eval_stats,
                        "stage_score": stage_score,
                        "full_score": full_score,
                        "hybrid_k2_score": hybrid_k2_score,
                        "selection_score": selection_score,
                    },
                    full_ckpt_best,
                )

                # 保存 best actor，供 eval_rollout.py 直接加载
                torch.save(
                    {
                        "model": ac.actor.state_dict(),
                        "episode": ep,
                        "avg_return": avg_return,
                        "meta": {
                            "N": int(env.N),
                            "shared_policy": True,
                            "full_control_eval": True,
                            "v4_multiseed_eval": True,
                            "v8_hybrid_select": True,
                            "eval_episodes": int(eval_episodes),
                            "eval_base_seed_stage": int(eval_base_seed_stage),
                            "eval_base_seed_full": int(eval_base_seed_full),
                            "eval_base_seed_hybrid_k2": int(eval_base_seed_hybrid_k2),
                            "selection_metric": "0.4 * full_score + 0.6 * hybrid_k2_score",
                        },
                    },
                    ckpt_best,
                )

                print(
                    f"[best] ep={ep} "
                    f"selection_score={selection_score:.4f} "
                    f"full_score={full_score:.4f} "
                    f"hybrid_k2_score={hybrid_k2_score:.4f} "
                    f"full_success={full_success:.3f} "
                    f"full_collision={full_collision:.3f} "
                    f"hybrid_success={hybrid_success:.3f} "
                    f"hybrid_collision={hybrid_collision:.3f}"
                )
            else:
                no_improve_evals += 1

            # 无论是不是 best，都保存当前 actor 为 last
            torch.save(
                {
                    "model": ac.actor.state_dict(),
                    "episode": ep,
                    "avg_return": avg_return,
                    "meta": {
                        "N": int(env.N),
                        "shared_policy": True,
                        "full_control_eval": True,
                        "v4_multiseed_eval": True,
                        "v8_hybrid_select": True,
                        "eval_episodes": int(eval_episodes),
                        "eval_base_seed_stage": int(eval_base_seed_stage),
                        "eval_base_seed_full": int(eval_base_seed_full),
                        "eval_base_seed_hybrid_k2": int(eval_base_seed_hybrid_k2),
                        "selection_metric": "0.4 * full_score + 0.6 * hybrid_k2_score",
                        "is_best_at_this_eval": bool(is_better),
                    },
                },
                ckpt_last,
            )

            # early stopping：连续若干次 eval 没提升，则提前停止
            if ep >= min_ep_before_early_stop and no_improve_evals >= patience_evals:
                print(
                    f"[early-stop] stop at ep={ep}, "
                    f"best_ep={best_ep}, "
                    f"best_score={best_score:.4f}, "
                    f"no_improve_evals={no_improve_evals}"
                )
                break

    print("Training done.")


if __name__ == "__main__":
    main()
