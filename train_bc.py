import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from usv_gnn_il.usv_gnn_il.utils.io import load_npz_episodes, flatten_to_steps
from usv_gnn_il.usv_gnn_il.gnn.graph_builder import build_graph_from_obs
from usv_gnn_il.usv_gnn_il.gnn.policy_gnn import PolicyGNN
from usv_gnn_il.usv_gnn_il.envs.leader_follower_env import LeaderFollowerUSVEnv


class StepDataset(Dataset):
    def __init__(self, steps, k=3, control_index=1, random_ci=False):
        self.steps = steps
        self.k = k
        self.control_index = int(control_index)
        self.random_ci = bool(random_ci)

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, idx):
        s = self.steps[idx]
        obs = {"p": s["p"], "psi": s["psi"], "v": s["v"], "goals": s["goals"]}
        x, edge_index, edge_attr = build_graph_from_obs(obs, k=self.k)

        u = np.asarray(s["u"], dtype=np.float32)  # (N,2)
        y = torch.tensor(u, dtype=torch.float32)  # (N,2)
        return x, edge_index, edge_attr, y


def collate_graphs(batch):
    # N fixed in our MVP, so we can just return as-is
    # batch_size=1 is simplest; for speed you can later use PyG Batch
    assert len(batch)==1
    return batch[0]

def main(data_dir=None, out_dir="runs/bc",
         device="cuda", epochs=5, lr=3e-4, k=3, limit_eps=None, control_index=1):

    here = os.path.dirname(__file__)                 # .../usv_gnn_il/train
    proj = os.path.abspath(os.path.join(here, "..")) # .../usv_gnn_il
    if data_dir is None:
        data_dir = os.path.join(proj, "data", "expert_data")

    episodes = load_npz_episodes(data_dir, limit=limit_eps)
    assert len(episodes) > 0, f"No episodes found in {data_dir}. Check path and file suffix."

    os.makedirs(out_dir, exist_ok=True)

    steps = flatten_to_steps(episodes)
    random.shuffle(steps)


    split = int(0.9 * len(steps))
    train_steps = steps[:split]
    val_steps = steps[split:]

    train_ds = StepDataset(train_steps, k=k, control_index=control_index, random_ci=False)
    val_ds = StepDataset(val_steps, k=k, control_index=control_index, random_ci=False)

    print("train_ds len =", len(train_ds))
    print("val_ds len =", len(val_ds) if 'val_ds' in locals() else None)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate_graphs, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_graphs, num_workers=0)
    # ---- pick device (auto fallback for sm_120 / RTX 5080) ----
    if isinstance(device, str):
        device = device.lower()

    if device in ("cuda", "gpu"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device in ("cpu", None):
        device = torch.device("cpu")
    else:
        device = torch.device(device)
    print("using device:", device)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    # else:
            #major, minor = torch.cuda.get_device_capability()
            # RTX 5080 Laptop = sm_120 (12.0). Your current torch build does NOT include sm_120 kernels.
            #if (major, minor) >= (12, 0):
                #print(f"[warn] detected GPU capability sm_{major}{minor}, but this torch build lacks sm_120 support; fallback to CPU.")
               # device = torch.device("cpu")
            #else:
                #device = torch.device("cuda")

    print("using device:", device)
    # ----------------------------------------------------------

    env = LeaderFollowerUSVEnv(N=train_steps[0]["u"].shape[0])
    assert len(train_steps) > 0, "Empty train_steps after loading & flattening."

    model = PolicyGNN(delta_max=env.delta_max, a_max=env.a_max, control_index=control_index).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def run_loader(loader, train=False):
        model.train(train)
        total=0.0; n=0
        for x, edge_index, edge_attr, y in loader:
            x = x.to(device)
            edge_index = edge_index.to(device)
            y = y.to(device)  # (N,2)

            pred = model(x, edge_index, edge_attr, return_all=True)  # (N,2)
            assert pred.shape == y.shape, f"shape mismatch pred={pred.shape}, y={y.shape}"

            scale = torch.tensor([env.delta_max, env.a_max], device=device, dtype=pred.dtype)
            pred_n = pred / scale
            y_n = y / scale

            w = torch.tensor([5.0, 1.0], device=device, dtype=pred.dtype)
            loss = torch.mean(((pred_n - y_n) ** 2) * w)

            # ---------------------------------------------------------

            if train:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            total += loss.item()
            n += 1
        return total / max(n,1)

    best_val = 1e9
    for ep in range(1, epochs+1):
        tr = run_loader(train_loader, train=True)
        va = run_loader(val_loader, train=False)
        print(f"[BC] epoch {ep:03d} train_mse={tr:.6f} val_mse={va:.6f}")

        if va < best_val:
            best_val = va
            torch.save(
                {"model": model.state_dict(),
                 "meta": {"N": int(env.N), "delta_max": float(env.delta_max), "a_max": float(env.a_max), "k": int(k)}},
                os.path.join(out_dir, "policy_best.pt")
            )

    print("Saved:", os.path.join(out_dir, "policy_best.pt"))

if __name__ == "__main__":
    main()
