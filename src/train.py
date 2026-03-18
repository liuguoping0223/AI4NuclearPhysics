"""
Training / evaluation pipeline for the GNN-Ising nuclear binding energy model.
"""

import argparse
import yaml
import torch
import numpy as np
import pandas as pd

from .graph_builder import build_nuclear_chart_graph
from .model import GNNIsing


# ------------------------------------------------------------------ #
# helpers
# ------------------------------------------------------------------ #
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_ame_data(cfg: dict) -> pd.DataFrame:
    """Load AME2020 data table (with BE column) and apply filters."""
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

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)

    train_mask[idx[:n_tr]] = True
    val_mask[idx[n_tr : n_tr + n_va]] = True
    test_mask[idx[n_tr + n_va :]] = True
    return train_mask, val_mask, test_mask


# ------------------------------------------------------------------ #
# main entry
# ------------------------------------------------------------------ #
def train(cfg_path: str):
    cfg = load_config(cfg_path)
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    target = cfg["data"].get("target", "be_per_a")  # "be_per_a" or "be"

    seed = tcfg.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── data ──
    df = load_ame_data(cfg)
    graph = build_nuclear_chart_graph(
        df,
        target=target,
        neighbor_dz=cfg["data"].get("neighbor_dz", 2),
        neighbor_dn=cfg["data"].get("neighbor_dn", 2),
    )

    target_label = "BE (MeV)" if target == "be" else "BE/A (MeV)"
    print(f"Target: {target_label}")
    print(
        f"Graph: {graph.num_nodes} nodes, {graph.num_edges} edges, "
        f"{graph.x.shape[1]} features"
    )
    print(
        f"Target range: [{graph.y.min().item():.3f}, {graph.y.max().item():.3f}] MeV"
    )

    tr_mask, va_mask, te_mask = create_masks(
        graph.num_nodes,
        train_ratio=tcfg.get("train_ratio", 0.8),
        val_ratio=tcfg.get("val_ratio", 0.1),
        seed=seed,
    )
    print(
        f"Split: {tr_mask.sum().item()} train / "
        f"{va_mask.sum().item()} val / {te_mask.sum().item()} test"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graph = graph.to(device)
    tr_mask = tr_mask.to(device)
    va_mask = va_mask.to(device)
    te_mask = te_mask.to(device)

    # ── model ──
    model = GNNIsing(
        in_dim=graph.x.shape[1],
        num_ldm_features=graph.num_ldm_features,
        hidden_dim=mcfg.get("hidden_dim", 64),
        num_layers=mcfg.get("num_layers", 3),
        dropout=mcfg.get("dropout", 0.1),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters  |  device={device}")

    epochs = tcfg.get("epochs", 2000)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.get("lr", 3e-3),
        weight_decay=tcfg.get("weight_decay", 1e-4),
    )

    warmup_epochs = tcfg.get("warmup_epochs", 50)
    cos_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=1e-6
    )
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
    )
    combined_scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cos_scheduler],
        milestones=[warmup_epochs],
    )

    # HuberLoss delta adapts to the target scale
    huber_delta = 5.0 if target == "be" else 0.05
    loss_fn = torch.nn.HuberLoss(delta=huber_delta)

    # ── training loop ──
    best_val_mae = float("inf")
    best_state = None
    patience_counter = 0
    early_stop_patience = tcfg.get("early_stop_patience", 500)

    # Display unit: always MeV for both targets
    unit = "MeV"

    print(f"\nTraining for up to {epochs} epochs …")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(graph)
        loss = loss_fn(pred[tr_mask], graph.y[tr_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        combined_scheduler.step()

        # evaluate every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                p = model(graph)
                tr_mae = (p[tr_mask] - graph.y[tr_mask]).abs().mean().item()
                va_mae = (p[va_mask] - graph.y[va_mask]).abs().mean().item()
                te_mae = (p[te_mask] - graph.y[te_mask]).abs().mean().item()

            if va_mae < best_val_mae:
                best_val_mae = va_mae
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 10

            if (epoch + 1) % 100 == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch+1:5d} | "
                    f"Train {tr_mae:9.4f} {unit} | "
                    f"Val {va_mae:9.4f} {unit} | "
                    f"Test {te_mae:9.4f} {unit} | "
                    f"LR {lr_now:.1e}"
                )

            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # ── restore best ──
    if best_state is not None:
        model.load_state_dict(best_state)

    # ── final evaluation ──
    model.eval()
    with torch.no_grad():
        pred_all = model(graph).cpu()
    y_all = graph.y.cpu()

    print("\n" + "=" * 60)
    print(f"Final results – target: {target_label}")
    print("=" * 60)
    for name, mask in [
        ("Train", tr_mask.cpu()),
        ("Val",   va_mask.cpu()),
        ("Test",  te_mask.cpu()),
        ("All",   torch.ones(len(y_all), dtype=torch.bool)),
    ]:
        err = pred_all[mask] - y_all[mask]
        mae  = err.abs().mean().item()
        rmse = (err ** 2).mean().sqrt().item()
        print(
            f"  {name:5s}: MAE = {mae:.4f} {unit}  |  "
            f"RMSE = {rmse:.4f} {unit}"
        )

    # ── learned LDM coefficients ──
    w = model.ldm_layer.weight.detach().cpu().numpy().flatten()
    b = model.ldm_layer.bias.detach().cpu().item()
    if target == "be":
        ldm_labels = ["volume(A)", "surface(A^2/3)", "Coulomb", "symmetry", "pairing"]
    else:
        ldm_labels = ["volume(const)", "surface(A^-1/3)", "Coulomb", "symmetry", "pairing"]
    print("\nLearned LDM linear weights:")
    for i, lbl in enumerate(ldm_labels):
        print(f"  w_{lbl:20s} = {w[i]:+.4f}")
    print(f"  bias                   = {b:+.4f}")

    # ── sample predictions ──
    print(f"\nSample predictions (first 20 test nuclei, {target_label}):")
    te_idx = torch.where(te_mask.cpu())[0][:20]
    for i in te_idx:
        row = df.iloc[i.item()]
        Z, N, A = int(row["Z"]), int(row["N"]), int(row["A"])
        el = row["el"]
        true_v = y_all[i].item()
        pred_v = pred_all[i].item()
        err = pred_v - true_v
        print(
            f"  {el:3s}  Z={Z:3d}  N={N:3d}  A={A:3d}  |  "
            f"True {true_v:10.4f}  Pred {pred_v:10.4f}  "
            f"Err {err:+8.4f} {unit}"
        )

    return model, graph, pred_all, y_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="configs/base.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
