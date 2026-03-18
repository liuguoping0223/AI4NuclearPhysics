import torch
import torch_geometric as tg


class GNNIsing(torch.nn.Module):
    def __init__(self, hidden_dim: int = 8):
        super().__init__()
        self.edge_encoder = torch.nn.Sequential(
            torch.nn.Linear(1, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

        self.node_encoder = torch.nn.Sequential(
            torch.nn.Linear(4, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

        self.pool = tg.nn.global_mean_pool

    def forward(self, data):
        x, edge_index, edge_weight, sigma = (
            data.x,
            data.edge_index,
            data.edge_weight,
            data.sigma,
        )

        if edge_index.numel() > 0:
            J_ij = self.edge_encoder(edge_weight)
            row, col = edge_index
            sigma_i = sigma[row]
            sigma_j = sigma[col]
            coupling_energy = -torch.sum(J_ij * sigma_i * sigma_j)
        else:
            coupling_energy = torch.tensor(0.0, dtype=sigma.dtype, device=sigma.device)

        h_i = self.node_encoder(x)
        field_energy = -torch.sum(h_i * sigma)
        total_energy = coupling_energy + field_energy
        return total_energy.view(1)

