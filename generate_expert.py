import os
import numpy as np
from usv_gnn_il.usv_gnn_il.envs.leader_follower_env import LeaderFollowerUSVEnv, wrap_to_pi


class HeuristicExpert:
    def __init__(self, env, k_heading=2.5, k_rep=1.6, rep_range=3.5,
                 v_pref=1.6, k_speed=1.2, slow_near_goal=3.0):
        self.env=env
        self.k_heading=k_heading
        self.k_rep=k_rep
        self.rep_range=rep_range
        self.v_pref=v_pref
        self.k_speed=k_speed
        self.slow_near_goal=slow_near_goal

    def act(self, obs):
        p, psi, v, goals = obs["p"], obs["psi"], obs["v"], obs["goals"]
        N = p.shape[0]
        action = np.zeros((N,2), float)

        for i in range(N):
            g = goals[i] - p[i]
            gnorm = np.linalg.norm(g) + 1e-8
            gdir = g / gnorm

            rep = np.zeros(2, float)
            for j in range(N):
                if j==i: continue
                rij = p[i]-p[j]
                dij = np.linalg.norm(rij)+1e-8
                if dij < self.rep_range:
                    strength = (1.0/dij - 1.0/self.rep_range)
                    rep += (rij/dij) * strength

            d = gdir + self.k_rep*rep
            if np.linalg.norm(d) < 1e-8:
                d = gdir
            psi_des = np.arctan2(d[1], d[0])
            epsi = wrap_to_pi(psi_des - psi[i])

            omega_cmd = self.k_heading * epsi
            v_eff = max(v[i], 0.2)
            delta_cmd = np.arctan((self.env.L * omega_cmd) / v_eff)

            dist = gnorm
            v_des = self.v_pref
            if dist < self.slow_near_goal:
                v_des *= dist / self.slow_near_goal

            crowd = np.clip(np.linalg.norm(rep), 0.0, 3.0)
            v_des *= 1.0/(1.0+0.9*crowd)

            a_cmd = self.k_speed*(v_des - v[i])

            action[i,0]=delta_cmd
            action[i,1]=a_cmd
        return action

def rollout_expert(env, expert):
    obs = env.reset()
    done=False
    X=[]; U=[]
    while not done:
        act = expert.act(obs)
        X.append({"p":obs["p"],"psi":obs["psi"],"v":obs["v"],"goals":obs["goals"]})
        U.append(act.copy())
        obs, _, done, info = env.step(act)
    # terminal obs not needed for BC
    return X, U, info

def pack_episode(X, U):
    # Convert list of dict to arrays
    T = len(U); N = U[0].shape[0]
    p = np.stack([x["p"] for x in X], axis=0)        # (T,N,2)
    psi = np.stack([x["psi"] for x in X], axis=0)    # (T,N)
    v = np.stack([x["v"] for x in X], axis=0)        # (T,N)
    goals = np.stack([x["goals"] for x in X], axis=0)# (T,N,2) (same each t)
    u = np.stack(U, axis=0)                          # (T,N,2)
    return dict(p=p, psi=psi, v=v, goals=goals, u=u)

def main(out_dir="expert_data", episodes=2000, N=6, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    env = LeaderFollowerUSVEnv(
        N=N, seed=seed,
        world_bounds=(-5,35,-15,15),
        max_steps=800,
        goal_radius=0.8,
    )

    expert = HeuristicExpert(env)

    stats=[]
    saved=0
    for ep in range(episodes):
        X,U,info = rollout_expert(env, expert)
        ep_data = pack_episode(X,U)

        path = os.path.join(out_dir, f"ep_{ep:05d}.npz")
        np.savez_compressed(path, **ep_data,
                            collided=info["collided"], arrived=info["arrived"],
                            out_of_bounds=info["out_of_bounds"], timeout=info["timeout"])
        stats.append(info)
        saved += 1

    success = np.mean([s["arrived"] and (not s["collided"]) and (not s["out_of_bounds"]) for s in stats])
    collision = np.mean([s["collided"] for s in stats])
    out = np.mean([s["out_of_bounds"] for s in stats])
    timeout = np.mean([s["timeout"] for s in stats])
    print(f"Saved {saved} episodes to {out_dir}")
    print(f"success={success:.3f} collision={collision:.3f} out={out:.3f} timeout={timeout:.3f}")



if __name__ == "__main__":
    main()
