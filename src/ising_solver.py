"""
Differentiable mean-field Ising solver.

Given per-node fields h_i and per-edge couplings J_ij, this module
iterates the mean-field self-consistency equations:

    h_eff_i = h_i + sum_j J_ij * m_j
    m_i     = tanh(beta * h_eff_i)

until convergence, then computes the Ising energy:

    E = - sum_i h_i * m_i  -  (1/2) * sum_{edges} J_ij * m_i * m_j

The entire procedure is differentiable (through the unrolled iterations),
so gradients flow back to the GNN that predicts h and J.

Physical meaning in the nuclear shell context:
  - h_i:   single-particle effective potential of orbital i
  - J_ij:  two-body coupling between orbitals i and j
  - m_i:   equilibrium "magnetization" = how orbital i participates
           in the nuclear ground state (+1: fully active, -1: inactive)
  - beta:  inverse temperature controlling spin sharpness
           (learnable; large beta -> sharper, more discrete spins)
"""

import torch
import torch.nn as nn
from torch_geometric.utils import scatter


class MeanFieldIsingSolver(nn.Module):
    """Differentiable mean-field Ising relaxation."""

    def __init__(
        self,
        num_iterations: int = 30,
        learnable_beta: bool = True,
        init_beta: float = 1.0,
        damping: float = 0.3,
    ):
        """
        Parameters
        ----------
        num_iterations : number of mean-field update steps
        learnable_beta : if True, beta is a trainable parameter
        init_beta : initial value of inverse temperature
        damping : mixing coefficient; m_new = (1-damping)*m_old + damping*m_update
                  Lower damping -> more stable but slower convergence
        """
        super().__init__()
        self.num_iterations = num_iterations
        self.damping = damping

        # beta = exp(log_beta) ensures positivity
        log_beta = torch.tensor(init_beta).log()
        if learnable_beta:
            self.log_beta = nn.Parameter(log_beta)
        else:
            self.register_buffer("log_beta", log_beta)

    @property
    def beta(self):
        return self.log_beta.exp()

    def forward(self, h, J, edge_index, batch=None):
        """
        Run mean-field Ising relaxation.

        Parameters
        ----------
        h : (N,)  per-node external field
        J : (E,)  per-edge coupling strength
        edge_index : (2, E)  edge indices
        batch : (N,)  graph index for each node (for batched graphs)

        Returns
        -------
        m : (N,)  equilibrium magnetizations
        energy : (B,)  per-graph Ising energy (B = number of graphs)
        """
        N = h.size(0)
        beta = self.beta
        src, dst = edge_index

        # Initialize magnetizations at zero (paramagnetic state)
        m = torch.zeros(N, device=h.device, dtype=h.dtype)

        # Mean-field iterations
        for _ in range(self.num_iterations):
            # Effective field: h_eff_i = h_i + sum_j J_ij * m_j
            msg = J * m[dst]
            h_eff = h + scatter(msg, src, dim=0, dim_size=N, reduce="sum")

            # Mean-field update with damping for stability
            m_new = torch.tanh(beta * h_eff)
            m = (1.0 - self.damping) * m + self.damping * m_new

        # Compute Ising energy
        # E = -sum_i h_i*m_i - (1/2)*sum_{edges} J_ij*m_i*m_j
        # Factor 1/2 because edges are stored bidirectionally
        e_field = -h * m                             # (N,)
        e_coupling = -0.5 * J * m[src] * m[dst]      # (E,)

        if batch is not None:
            num_graphs = batch.max().item() + 1
            energy = scatter(e_field, batch, dim=0,
                             dim_size=num_graphs, reduce="sum")
            edge_batch = batch[src]
            energy = energy + scatter(e_coupling, edge_batch, dim=0,
                                      dim_size=num_graphs, reduce="sum")
        else:
            energy = (e_field.sum() + e_coupling.sum()).unsqueeze(0)

        return m, energy
