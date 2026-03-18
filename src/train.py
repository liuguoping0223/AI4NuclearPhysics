"""
Training / evaluation pipeline for the GNN-Ising nuclear binding energy model.

Supports two modes via config:
  - physics: mean_field   + builder: nuclear_chart  (original scheme)
  - physics: shell_layer  + builder: shell_layer    (Scheme B)
"""

import argparse
import yaml
import torch
import numpy as np
import pandas as pd

from torch_geometric.loader import DataLoader

from .physics import MeanFieldIsing, ShellLayerIsing
from .builders import NuclearChartBuilder, ShellLayerBuilder
from .model import GNNIsing


# ------------------------------------------------------------------ #
# registry: select physics model and builder from config strings
# ------------------------------------------------------------------ #
PHYSICS_REGISTRY = {
    "mean_field": MeanFieldIsing,
    "shell_layer": ShellLayerIsing,
}

BUILDER_REGISTRY = {
    "nuclear_chart": NuclearChartBuilder,
    "shell_layer": ShellLayerBuilder,
}


# ------------------------------------------------------------------ #
# helpers
# ------------------------------------------------------------------ #
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_ame_data(cfg: dict) -> pd.DataFrame:
    dcfg = cfg["data"]
    df = pd.read_csv(dcfg["ame_path"], sep="\t", engine="python")
    z_min = dcfg.get("z_min", 8)
    n_min = dcfg.get("n_min", 8)
    df = df[(df["Z"] >= z_min) & (df["N"] >= n_min)].reset_index(drop=True)
    print(f"Loaded {len(df)} nuclei (Z >= {z_min}, N >= {n_min})")
    return df


def create_masks(n: int, train_ratio=0.8, val_ratio=0.1, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_tr = int(n * train_ratio)
    n_va = int(n * val_ratio)
    tr = torch.zeros(n, dtype=torch.bool)
    va = torch.zeros(n, dtype=torch.bool)
    te = torch.zeros(n, dtype=torch.bool)
    tr[idx[:n_tr]] = True
    va[idx[n_tr : n_tr + n_va]] = True
    te[idx[n_tr + n_va :]] = True
    return tr, va, te


def split_graph_list(graphs, train_ratio=0.8, val_ratio=0.1, seed=42):
    """Split a list of graphs into train/val/test sets."""
    rng = np.random.RandomState(seed)
    n = len(graphs)
    idx = rng.permutation(n)
    n_tr = int(n * train_ratio)
    n_va = int(n * val_ratio)
    tr_graphs = [graphs[i] for i in idx[:n_tr]]
    va_graphs = [graphs[i] for i in idx[n_tr : n_tr + n_va]]
    te_graphs = [graphs[i] for i in idx[n_tr + n_va :]]
    return tr_graphs, va_graphs, te_graphs


# ================================================================== #
# Mean-field training (single global graph, node-level masks)
# ================================================================== #
def train_mean_field(cfg: dict, df: pd.DataFrame):
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    target = cfg["data"].get("target", "be")
    seed = tcfg.get("seed", 42)

    physics = MeanFieldIsing()
    builder = NuclearChartBuilder()

    graph = builder.build(
        df, physics, target=target,
        neighbor_dz=cfg["data"].get("neighbor_dz", 2),
        neighbor_dn=cfg["data"].get("neighbor_dn", 2),
    )

    target_label = "BE (MeV)" if target == "be" else "BE/A (MeV)"
    print(f"Target: {target_label}")
    print(f"Graph : {graph.num_nodes} nodes, {graph.num_edges} edges, "
          f"{graph.x.shape[1]} node features, {physics.num_ising_factors} Ising factors")
    print(f"Range : [{graph.y.min():.3f}, {graph.y.max():.3f}] MeV")

    tr_mask, va_mask, te_mask = create_masks(
        graph.num_nodes,
        train_ratio=tcfg.get("train_ratio", 0.8),
        val_ratio=tcfg.get("val_ratio", 0.1),
        seed=seed,
    )
    print(f"Split : {tr_mask.sum().item()} train / "
          f"{va_mask.sum().item()} val / {te_mask.sum().item()} test")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graph = graph.to(device)
    tr_mask, va_mask, te_mask = tr_mask.to(device), va_mask.to(device), te_mask.to(device)

    model = GNNIsing(
        in_dim=graph.x.shape[1],
        num_ising_factors=physics.num_ising_factors,
        hidden_dim=mcfg.get("hidden_dim", 64),
        num_layers=mcfg.get("num_layers", 4),
        dropout=mcfg.get("dropout", 0.1),
        mode="mean_field",
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model : {n_params:,} params  |  device={device}")

    epochs = tcfg.get("epochs", 2000)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.get("lr", 3e-3),
        weight_decay=tcfg.get("weight_decay", 1e-4),
    )
    warmup_epochs = tcfg.get("warmup_epochs", 50)
    cos_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=1e-6)
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cos_sched], milestones=[warmup_epochs])

    huber_delta = 5.0 if target == "be" else 0.05
    loss_fn = torch.nn.HuberLoss(delta=huber_delta)

    best_val_mae = float("inf")
    best_state = None
    patience_ctr = 0
    early_stop = tcfg.get("early_stop_patience", 500)

    print(f"\nTraining for up to {epochs} epochs ...\n")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred, _ = model(graph)
        loss = loss_fn(pred[tr_mask], graph.y[tr_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                p, _ = model(graph)
                tr_mae = (p[tr_mask] - graph.y[tr_mask]).abs().mean().item()
                va_mae = (p[va_mask] - graph.y[va_mask]).abs().mean().item()
                te_mae = (p[te_mask] - graph.y[te_mask]).abs().mean().item()

            if va_mae < best_val_mae:
                best_val_mae = va_mae
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_ctr = 0
            else:
                patience_ctr += 10

            if (epoch + 1) % 100 == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(f"Epoch {epoch+1:5d} | Train {tr_mae:9.4f} | "
                      f"Val {va_mae:9.4f} | Test {te_mae:9.4f} MeV | LR {lr:.1e}")

            if patience_ctr >= early_stop:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_state:
        model.load_state_dict(best_state)

    # ── evaluation ──
    model.eval()
    with torch.no_grad():
        pred_all, c_all = model(graph)
        pred_all = pred_all.cpu()
        c_all = c_all.cpu()
    y_all = graph.y.cpu()

    _print_results(pred_all, y_all, tr_mask.cpu(), va_mask.cpu(), te_mask.cpu(),
                   target_label, physics, c_all, df)
    return model, graph, pred_all, y_all


# ================================================================== #
# Shell-layer training (batched per-nucleus graphs)
# ================================================================== #
def train_shell_layer(cfg: dict, df: pd.DataFrame):
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    target = cfg["data"].get("target", "be")
    seed = tcfg.get("seed", 42)

    physics = ShellLayerIsing()
    builder = ShellLayerBuilder()

    print("Building shell-layer graphs ...")
    graphs = builder.build(df, physics, target=target)
    print(f"Built {len(graphs)} graphs")

    # Stats on graph sizes
    n_nodes = [g.num_nodes for g in graphs]
    n_edges = [g.num_edges for g in graphs]
    print(f"Nodes per nucleus: {min(n_nodes)}-{max(n_nodes)} "
          f"(mean {np.mean(n_nodes):.1f})")
    print(f"Edges per nucleus: {min(n_edges)}-{max(n_edges)} "
          f"(mean {np.mean(n_edges):.1f})")

    tr_graphs, va_graphs, te_graphs = split_graph_list(
        graphs,
        train_ratio=tcfg.get("train_ratio", 0.8),
        val_ratio=tcfg.get("val_ratio", 0.1),
        seed=seed,
    )
    print(f"Split : {len(tr_graphs)} train / {len(va_graphs)} val / "
          f"{len(te_graphs)} test")

    batch_size = tcfg.get("batch_size", 64)
    tr_loader = DataLoader(tr_graphs, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_graphs, batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(te_graphs, batch_size=batch_size, shuffle=False)

    target_label = "BE (MeV)" if target == "be" else "BE/A (MeV)"
    print(f"Target: {target_label}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_dim = graphs[0].x.shape[1]
    edge_feat_dim = graphs[0].edge_attr.shape[1] if graphs[0].edge_attr.numel() > 0 else 0
    ising_solver_cfg = cfg.get("ising_solver", {})
    model = GNNIsing(
        in_dim=in_dim,
        hidden_dim=mcfg.get("hidden_dim", 64),
        num_layers=mcfg.get("num_layers", 4),
        dropout=mcfg.get("dropout", 0.1),
        mode="shell_layer",
        edge_feat_dim=edge_feat_dim,
        ising_solver_cfg=ising_solver_cfg,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model : {n_params:,} params  |  device={device}")

    epochs = tcfg.get("epochs", 2000)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.get("lr", 3e-3),
        weight_decay=tcfg.get("weight_decay", 1e-4),
    )
    warmup_epochs = tcfg.get("warmup_epochs", 50)
    cos_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=1e-6)
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cos_sched], milestones=[warmup_epochs])

    huber_delta = 5.0 if target == "be" else 0.05
    loss_fn = torch.nn.HuberLoss(delta=huber_delta)

    best_val_mae = float("inf")
    best_state = None
    patience_ctr = 0
    early_stop = tcfg.get("early_stop_patience", 500)

    print(f"\nTraining for up to {epochs} epochs ...\n")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch in tr_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            pred, _ = model(batch)
            loss = loss_fn(pred, batch.y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item() * pred.size(0)
        scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            tr_mae = _eval_loader(model, tr_loader, device)
            va_mae = _eval_loader(model, va_loader, device)
            te_mae = _eval_loader(model, te_loader, device)

            if va_mae < best_val_mae:
                best_val_mae = va_mae
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_ctr = 0
            else:
                patience_ctr += 10

            if (epoch + 1) % 100 == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(f"Epoch {epoch+1:5d} | Train {tr_mae:9.4f} | "
                      f"Val {va_mae:9.4f} | Test {te_mae:9.4f} MeV | LR {lr:.1e}")

            if patience_ctr >= early_stop:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_state:
        model.load_state_dict(best_state)

    # ── evaluation ──
    model.eval()
    all_loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    pred_all, y_all = _collect_predictions(model, all_loader, device)

    print(f"\n{'='*62}")
    print(f"Final results - target: {target_label}")
    print("=" * 62)
    tr_mae = _eval_loader(model, tr_loader, device)
    va_mae = _eval_loader(model, va_loader, device)
    te_mae = _eval_loader(model, te_loader, device)
    all_mae = (pred_all - y_all).abs().mean().item()
    all_rmse = ((pred_all - y_all) ** 2).mean().sqrt().item()
    print(f"  Train: MAE = {tr_mae:.4f} MeV")
    print(f"  Val  : MAE = {va_mae:.4f} MeV")
    print(f"  Test : MAE = {te_mae:.4f} MeV")
    print(f"  All  : MAE = {all_mae:.4f} MeV  |  RMSE = {all_rmse:.4f} MeV")

    # Ising dynamics diagnostics
    with torch.no_grad():
        sample_batch = next(iter(DataLoader(graphs[:64], batch_size=64)))
        sample_batch = sample_batch.to(device)
        _, ising_info = model(sample_batch)
    beta_val = ising_info["beta"].item()
    h_vals = ising_info["h"].cpu()
    J_vals = ising_info["J"].cpu()
    m_vals = ising_info["m"].cpu()
    print(f"\nIsing dynamics diagnostics (sample of 64 nuclei):")
    print(f"  beta (inverse temperature): {beta_val:.4f}")
    print(f"  h_i  (orbital field):  mean={h_vals.mean():.4f}  "
          f"std={h_vals.std():.4f}  range=[{h_vals.min():.4f}, {h_vals.max():.4f}]")
    print(f"  J_ij (coupling):       mean={J_vals.mean():.4f}  "
          f"std={J_vals.std():.4f}  range=[{J_vals.min():.4f}, {J_vals.max():.4f}]")
    print(f"  m_i  (magnetization):  mean={m_vals.mean():.4f}  "
          f"std={m_vals.std():.4f}  range=[{m_vals.min():.4f}, {m_vals.max():.4f}]")

    # Sample predictions
    print(f"\nSample predictions ({target_label}, first 20 test nuclei):")
    for i, g in enumerate(te_graphs[:20]):
        Z = g.z_val.item()
        N = g.n_val.item()
        A = g.a_val.item()
        row = df[(df["Z"] == Z) & (df["N"] == N)].iloc[0]
        el = row["el"]
        true_v = g.y.item()
        # predict single graph
        g_dev = g.to(device)
        with torch.no_grad():
            p, _ = model(g_dev)
        pred_v = p.item()
        err = pred_v - true_v
        print(f"  {el:3s}  Z={Z:3d}  N={N:3d}  A={A:3d}  |  "
              f"True {true_v:10.4f}  Pred {pred_v:10.4f}  Err {err:+8.4f} MeV")

    return model, graphs, pred_all, y_all


def _eval_loader(model, loader, device):
    """Compute MAE over a DataLoader."""
    total_err = 0.0
    total_n = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred, _ = model(batch)
            total_err += (pred - batch.y.view(-1)).abs().sum().item()
            total_n += pred.size(0)
    return total_err / max(total_n, 1)


def _collect_predictions(model, loader, device):
    """Collect all predictions and targets from a DataLoader."""
    preds, ys = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred, _ = model(batch)
            preds.append(pred.cpu())
            ys.append(batch.y.view(-1).cpu())
    return torch.cat(preds), torch.cat(ys)


def _print_results(pred_all, y_all, tr_mask, va_mask, te_mask,
                   target_label, physics, c_all, df):
    """Print evaluation results for mean-field mode."""
    print(f"\n{'='*62}")
    print(f"Final results - target: {target_label}")
    print("=" * 62)
    for name, mask in [("Train", tr_mask), ("Val", va_mask),
                       ("Test", te_mask),
                       ("All", torch.ones(len(y_all), dtype=torch.bool))]:
        err = pred_all[mask] - y_all[mask]
        mae = err.abs().mean().item()
        rmse = (err ** 2).mean().sqrt().item()
        print(f"  {name:5s}: MAE = {mae:.4f} MeV  |  RMSE = {rmse:.4f} MeV")

    print(f"\nLearned Ising parameters (mean +/- std over all nuclei):")
    for k, label in enumerate(physics.factor_labels):
        vals = c_all[:, k]
        print(f"  {label:30s}:  {vals.mean():+.6f} +/- {vals.std():.6f}")

    print(f"\nSample predictions ({target_label}, first 20 test nuclei):")
    te_idx = torch.where(te_mask)[0][:20]
    for i in te_idx:
        row = df.iloc[i.item()]
        Z, N, A = int(row["Z"]), int(row["N"]), int(row["A"])
        el = row["el"]
        true_v = y_all[i].item()
        pred_v = pred_all[i].item()
        err = pred_v - true_v
        print(f"  {el:3s}  Z={Z:3d}  N={N:3d}  A={A:3d}  |  "
              f"True {true_v:10.4f}  Pred {pred_v:10.4f}  Err {err:+8.4f} MeV")


# ================================================================== #
# unified entry point
# ================================================================== #
def train(cfg_path: str):
    cfg = load_config(cfg_path)
    tcfg = cfg["training"]
    seed = tcfg.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = load_ame_data(cfg)

    physics_name = cfg.get("physics", {}).get("type", "mean_field")
    print(f"Physics model: {physics_name}")

    if physics_name == "mean_field":
        return train_mean_field(cfg, df)
    elif physics_name == "shell_layer":
        return train_shell_layer(cfg, df)
    else:
        raise ValueError(f"Unknown physics model: {physics_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
