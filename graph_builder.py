import numpy as np
import torch


def build_graph_from_obs(obs, k=3, self_loops=False):
    """
    obs: dict with p(N,2), psi(N,), v(N,), goals(N,2)
    Return:
      x: (N,F) torch.float
      edge_index: (2,E) torch.long
      edge_attr: (E,Fe) torch.float
    """
    p = obs["p"]
    psi = obs["psi"]
    v = obs["v"]
    goals = obs["goals"]
    N = p.shape[0]

    # Node features: relative-to-own-goal + heading + speed
    rel_goal = goals - p                      # (N,2)
    dist_goal = np.linalg.norm(rel_goal, axis=1, keepdims=True)
    x = np.concatenate([
        rel_goal,                             # dxg, dyg
        dist_goal,                            # |goal|
        np.cos(psi)[:,None],
        np.sin(psi)[:,None],
        v[:,None]
    ], axis=1)                                # F=6

    # Build edges by kNN in position space
    D = np.linalg.norm(p[:,None,:] - p[None,:,:], axis=-1)  # (N,N)
    np.fill_diagonal(D, np.inf)

    src_list, dst_list, ea_list = [], [], []
    for i in range(N):
        nn = np.argsort(D[i])[:k]
        for j in nn:
            if (not self_loops) and (i == j):
                continue
            # edge j -> i (message from neighbor j to i)
            src_list.append(j)
            dst_list.append(i)

            dp = p[j] - p[i]                 # neighbor relative position
            dv = v[j] - v[i]
            dpsi = np.arctan2(np.sin(psi[j]-psi[i]), np.cos(psi[j]-psi[i]))
            dij = np.linalg.norm(dp)
            edge_attr = np.array([dp[0], dp[1], dij, dv, dpsi], dtype=np.float32)  # Fe=5
            ea_list.append(edge_attr)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(np.stack(ea_list, axis=0), dtype=torch.float32)
    x = torch.tensor(x, dtype=torch.float32)
    return x, edge_index, edge_attr
