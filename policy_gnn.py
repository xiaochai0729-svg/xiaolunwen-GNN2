import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

# 建议：把这些 print 删掉或注释掉，否则每次 import 都打印
# import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available())
# import torch_geometric; print('pyg', torch_geometric.__version__)
# from torch_geometric.nn import SAGEConv; print(SAGEConv)

class PolicyGNN(nn.Module):
    def __init__(self, node_dim=6, edge_dim=5, hidden=128, layers=2,
                 delta_max=0.436332, a_max=0.8, control_index=1):
        super().__init__()
        self.delta_max = float(delta_max)
        self.a_max = float(a_max)
        self.control_index = int(control_index)

        self.in_mlp = nn.Sequential(
            nn.Linear(node_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU()
        )

        self.convs = nn.ModuleList()
        for _ in range(layers):
            self.convs.append(SAGEConv(hidden, hidden))

        self.out_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2)
        )

    def forward(self,x,edge_index,edge_attr=None,batch=None,control_index=None,
            return_all=False,
            return_h=False,
    ):
        """
        x: (N, node_dim)
        edge_index: (2, E)
        edge_attr: optional
        control_index: int, 本次要控制的 agent index（episode 随机）
        return_all: True -> 返回所有节点动作 (N,2)
        return_h: True -> 同时返回 embedding（return_all 时返回 (U,H)，否则返回 (u_i,h_i)）
        """
        # --- 你的 encoder 部分（按你原始实现） ---
        h = self.in_mlp(x)
        for conv in self.convs:
            h = F.relu(conv(h, edge_index))

        # --- 你的 actor head（按你原始实现） ---
        u = torch.tanh(self.out_mlp(h))
        u = torch.stack([u[:, 0] * self.delta_max, u[:, 1] * self.a_max], dim=1)  # (N,2)

        if return_all:
            return (u, h) if return_h else u

        # 选择 controlled agent
        if batch is None:
            idx = self.control_index if control_index is None else int(control_index)
            return (u[idx], h[idx]) if return_h else u[idx]

        # 你如果有 batch（多图）逻辑，先保留你原来的；
        # 本次 GAIL 单环境单图训练，不走 batch 分支也可以。
        idx = self.control_index if control_index is None else int(control_index)
        return (u[idx], h[idx]) if return_h else u[idx]

        # (下面这段你现在的 batch 支持可以先保留不动)
        num_graphs = int(batch.max().item()) + 1
        if not torch.is_tensor(control_index):
            control_index = torch.full((num_graphs,), int(control_index), device=u.device, dtype=torch.long)
        else:
            control_index = control_index.to(u.device).long()

        counts = torch.bincount(batch, minlength=num_graphs)
        assert torch.all(counts == counts[0]), "需要每张图固定 N 才能这样取 index"
        N = int(counts[0].item())
        base = torch.arange(num_graphs, device=u.device) * N
        idx = base + control_index
        return u[idx]

