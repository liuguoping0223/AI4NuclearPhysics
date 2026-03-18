import torch
import torch_geometric as tg


def build_nuclear_ising_graph(z, n, be_norm, be_true, r0: float = 1.2):
    """
    Build nucleon-level Ising graph for a single nucleus.

    Node:
        each proton / neutron (σ=+1 proton, σ=-1 neutron)
    Node features x:
        [σ, Z_flag, r, shell_flag]
    Edges:
        connect close nucleons (r < 2 fm), edge feature used to learn J_ij
    Output:
        torch_geometric.data.Data with:
            x, edge_index, edge_weight, sigma, y (normalized BE),
            be_true (MeV), Z, N, A
    """
    num_protons = int(z)
    num_neutrons = int(n)
    total_nucleons = num_protons + num_neutrons
    A = float(total_nucleons)

    # Ising spin σ: true spin degree of freedom (±1) for each nucleon
    sigma = torch.randint(low=0, high=2, size=(total_nucleons, 1), dtype=torch.float)
    sigma = sigma * 2.0 - 1.0  # map {0,1} -> {-1,+1}

    # Isospin / identity flag: proton = 1, neutron = 0
    z_flag = torch.tensor(
        [1.0] * num_protons + [0.0] * num_neutrons,
        dtype=torch.float,
    ).reshape(-1, 1)

    # radius of nucleus R(A) = r0 * A^{1/3}, then sample nucleon radii in [0, R(A)]
    R_A = r0 * (A ** (1.0 / 3.0))
    u = torch.rand(total_nucleons, 1)
    r = u * R_A
    shell_flag = torch.tensor(
        [
            1.0 if (z in [8, 20, 50, 82] or n in [8, 20, 50, 82]) else 0.0
            for _ in range(total_nucleons)
        ],
        dtype=torch.float,
    ).reshape(-1, 1)

    x = torch.cat([sigma, z_flag, r, shell_flag], dim=1)

    edge_index = []
    edge_weight = []
    for i in range(total_nucleons):
        for j in range(i + 1, total_nucleons):
            dist = torch.norm(r[i] - r[j])
            if dist < 2.0:
                edge_index.append([i, j])
                edge_index.append([j, i])
                w_ij = 1 / (dist**2)
                edge_weight.append(w_ij)
                edge_weight.append(w_ij)

    if edge_index:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t()
        edge_weight = torch.tensor(edge_weight, dtype=torch.float).reshape(-1, 1)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0, 1), dtype=torch.float)

    graph = tg.data.Data(
        x=x,
        edge_index=edge_index,
        edge_weight=edge_weight,
        sigma=sigma,
        y=torch.tensor([be_norm], dtype=torch.float),
        be_true=torch.tensor([be_true], dtype=torch.float),
        Z=torch.tensor([float(z)], dtype=torch.float),
        N=torch.tensor([float(n)], dtype=torch.float),
        A=torch.tensor([float(total_nucleons)], dtype=torch.float),
    )
    return graph

