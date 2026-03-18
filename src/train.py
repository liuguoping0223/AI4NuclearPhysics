import argparse
import yaml
import torch
import torch_geometric as tg
import pandas as pd

from .graph_builder import build_nuclear_ising_graph
from .model import GNNIsing


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_ame_dataset(cfg: dict):
    data_cfg = cfg["data"]
    print("Step 1: loading AME2020 measured nuclei data ...")

    ame_cols = ["N", "Z", "A", "el", "ME_keV", "unc1_keV", "BEA_keV", "unc2_keV"]
    data_path = data_cfg["ame_path"]
    data = pd.read_csv(
        data_path,
        sep=r"\s+",
        header=0,
        names=ame_cols,
        engine="python",
    )
    print(f"  Loaded {len(data)} nuclei from {data_path}")

    z_min = data_cfg.get("z_min", 0)
    n_min = data_cfg.get("n_min", 0)
    data = data[(data["Z"] >= z_min) & (data["N"] >= n_min)].reset_index(drop=True)
    print(f"  Filtered to Z>={z_min}, N>={n_min}: {len(data)} nuclei remain")

    use_subset = data_cfg.get("use_subset", False)
    subset_size = data_cfg.get("subset_size", 100)
    if use_subset:
        data = data.head(subset_size).copy()
        print(f"  [DEBUG] Using subset of first {len(data)} nuclei for fast testing")

    data["BE_exp_MeV"] = data["BEA_keV"] * data["A"] / 1000.0
    print("Step 2: computed BE_exp_MeV from BE/A and A")

    be_values = data["BE_exp_MeV"].values
    be_mean = be_values.mean()
    be_std = be_values.std()
    print(f"  BE_exp_MeV mean={be_mean:.2f}, std={be_std:.2f}")

    graph_list = []
    for idx, (_, row) in enumerate(data.iterrows()):
        z = row["Z"]
        n = row["N"]
        be_true = row["BE_exp_MeV"]
        be_norm = (be_true - be_mean) / be_std
        graph = build_nuclear_ising_graph(z, n, be_norm, be_true)
        graph_list.append(graph)
        if (idx + 1) % 200 == 0:
            print(f"  Built graphs for {idx + 1} nuclei ...")
    print(f"Step 3: finished building {len(graph_list)} graphs")

    return graph_list, be_mean, be_std


def train(cfg_path: str):
    cfg = load_config(cfg_path)

    train_cfg = cfg["training"]
    model_cfg = cfg["model"]

    seed = train_cfg.get("seed", 42)
    torch.manual_seed(seed)

    graph_list, be_mean, be_std = load_ame_dataset(cfg)
    loader = tg.loader.DataLoader(
        graph_list,
        batch_size=train_cfg.get("batch_size", 1),
        shuffle=True,
    )
    print("Step 4: created DataLoader")

    model = GNNIsing(hidden_dim=model_cfg.get("hidden_dim", 8))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg.get("lr", 1e-3),
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    loss_fn = torch.nn.L1Loss()

    print("Step 5: start training ...")
    epochs = train_cfg.get("epochs", 50)
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_idx, batch in enumerate(loader):
            optimizer.zero_grad()
            pred_be = model(batch)
            loss = loss_fn(pred_be, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if batch_idx < 3 and (epoch + 1) == 1:
                print(f"  Epoch 1, batch {batch_idx+1}, loss={loss.item():.4f}")
        avg_loss = total_loss / len(loader)
        if (epoch + 1) % 10 == 0:
            approx_mae_mev = avg_loss * be_std
            print(f"Epoch {epoch+1}, MAE Loss (approx): {approx_mae_mev:.4f} MeV")

    model.eval()
    with torch.no_grad():
        first_graph = graph_list[0]
        h_i = model.node_encoder(first_graph.x).detach().cpu().numpy().reshape(-1)
        Z_val = int(first_graph.Z.item())
        N_val = int(first_graph.N.item())
        A_val = int(first_graph.A.item())
        print(f"\n第一个核素 (Z={Z_val}, N={N_val}, A={A_val}) 的核子 h_i 值：")

        # According to construction order in graph_builder: first Z_val protons, then N_val neutrons
        num_protons = Z_val
        num_neutrons = N_val
        proton_indices = list(range(num_protons))
        neutron_indices = list(range(num_protons, num_protons + num_neutrons))

        num_show = min(8, len(proton_indices))
        if num_show > 0:
            print(f"前{num_show}个质子的h_i：{h_i[:num_show]}")
        else:
            print("该核素中没有质子。")

        num_show_n = min(8, len(neutron_indices))
        if num_show_n > 0:
            print(f"前{num_show_n}个中子的h_i：{h_i[num_protons:num_protons + num_show_n]}")
        else:
            print("该核素中没有中子。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()

