"""Stage 3: GraphSAGE and GCN, which also learn from who paid whom."""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import ParameterGrid
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import to_undirected

from common import ILLICIT, OUTPUT_DIR, SPLITS, load_data
from stage2_baseline import SEEDS, illicit_scores

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONV_LAYERS = {"SAGE": SAGEConv, "GCN": GCNConv}
HIDDEN = 128  # size of each transaction's embedding
MAX_EPOCHS = 300
PATIENCE = 50  # stop after this many epochs without a better validation F1
SEARCH_SEEDS = [0, 1]  # GNN scores vary by seed, so average two per setting

PARAM_GRID = {
    "lr": [0.01, 0.003],  # how big each learning step is
    "dropout": [0.2, 0.5],  # share of values hidden in training, to curb memorising
    "illicit_weight": [3.0, 8.0],  # how much more an illicit mistake costs
}


class GNN(nn.Module):
    def __init__(self, kind, in_features, dropout):
        super().__init__()
        conv = CONV_LAYERS[kind]
        self.conv1 = conv(in_features, HIDDEN)  # looks at direct neighbours
        self.conv2 = conv(HIDDEN, HIDDEN)  # reaches neighbours of neighbours
        self.out = nn.Linear(HIDDEN, 2)  # scores for licit and illicit
        self.dropout = dropout

    def embed(self, x, edge_index):
        """128 numbers summarising each transaction and its neighbourhood."""
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, self.dropout, self.training)
        return F.relu(self.conv2(x, edge_index))

    def forward(self, x, edge_index):
        x = self.embed(x, edge_index)
        x = F.dropout(x, self.dropout, self.training)
        return self.out(x)


def prepare_graph():
    """Load the graph, scale the features and move everything to the device."""
    data = load_data()

    # Learn the scaling from the training period only, so nothing about later
    # periods leaks in. Unknown nodes can help here: no labels are used.
    first, last = SPLITS["train"]
    in_train = (data.time_step >= first) & (data.time_step <= last)
    mean = data.x[in_train].mean(dim=0)
    std = data.x[in_train].std(dim=0)
    std[std < 1e-6] = 1.0  # avoid dividing by zero for constant features
    data.x = (data.x - mean) / std

    # Let information flow both ways: from payer to payee and back.
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    return data.to(DEVICE)


@torch.no_grad()
def illicit_probability(model, data):
    model.eval()
    return model(data.x, data.edge_index).softmax(dim=1)[:, ILLICIT].cpu().numpy()


def score(probs, data, split):
    mask = data[f"{split}_mask"].cpu().numpy()
    labels = data.y.cpu().numpy()
    return illicit_scores(labels[mask], (probs[mask] >= 0.5).astype(int))


def train_gnn(kind, params, data, seed):
    """Train one model and return it as it was at its best validation F1."""
    torch.manual_seed(seed)
    model = GNN(kind, data.num_features, params["dropout"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=5e-4)
    class_weights = torch.tensor([1.0, params["illicit_weight"]], device=DEVICE)
    best_f1, best_epoch, best_state = -1.0, 0, None

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)  # every node passes messages...
        loss = F.cross_entropy(  # ...but only labelled training nodes are marked
            logits[data.train_mask], data.y[data.train_mask], weight=class_weights
        )
        loss.backward()
        optimizer.step()

        val_f1 = score(illicit_probability(model, data), data, "val")["f1"]
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, best_f1, best_epoch


def choose_params(kind, data):
    """Best average validation F1 wins. Never looks at test."""
    grid = list(ParameterGrid(PARAM_GRID))
    print(f"\n=== {kind}: trying {len(grid)} settings on validation ===", flush=True)
    rows = []
    for i, params in enumerate(grid, start=1):
        f1 = np.mean([train_gnn(kind, params, data, seed)[1] for seed in SEARCH_SEEDS])
        rows.append({"model": kind, **params, "val_f1": f1})
        print(f"[{i}/{len(grid)}] F1 {f1:.3f}  {params}", flush=True)
    best = int(np.argmax([row["val_f1"] for row in rows]))
    return grid[best], rows


def print_summary(name, results):
    for split in ("val", "test"):
        part = results[results["split"] == split]
        summary = "  ".join(
            f"{metric} {part[metric].mean():.3f} +/- {part[metric].std():.3f}"
            for metric in ("precision", "recall", "f1")
        )
        print(f"{name:<14} {split:<5} {summary}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Using device: {DEVICE}")
    data = prepare_graph()
    search_rows, result_rows, all_probs, checkpoints = [], [], {}, {}

    for kind in CONV_LAYERS:
        params, rows = choose_params(kind, data)
        search_rows += rows
        print(f"Chosen for {kind}: {params}")

        # The settings are now fixed, so we can look at the test scores.
        probs_per_seed, states = [], []
        for seed in SEEDS:
            model, _, epoch = train_gnn(kind, params, data, seed)
            probs = illicit_probability(model, data)
            probs_per_seed.append(probs)
            states.append({k: v.cpu() for k, v in model.state_dict().items()})
            for split in ("val", "test"):
                result_rows.append(
                    {"model": kind, "seed": seed, "split": split, **score(probs, data, split)}
                )
            print(f"Final {kind}, seed {seed}: best epoch {epoch}", flush=True)
        all_probs[kind] = np.stack(probs_per_seed).astype(np.float32)
        checkpoints[kind] = {"params": params, "seeds": SEEDS, "states": states}

    results = pd.DataFrame(result_rows)
    pd.DataFrame(search_rows).to_csv(OUTPUT_DIR / "stage3_validation_search.csv", index=False)
    results.to_csv(OUTPUT_DIR / "stage3_results.csv", index=False)
    np.savez_compressed(OUTPUT_DIR / "stage3_gnn_probs.npz", **all_probs)
    torch.save(checkpoints, OUTPUT_DIR / "stage3_models.pt")  # reused in stage 4

    print(f"\n=== Illicit class, mean +/- std over {len(SEEDS)} seeds ===")
    print_summary("Random forest", pd.read_csv(OUTPUT_DIR / "stage2_results.csv"))
    for kind in CONV_LAYERS:
        print_summary(kind, results[results["model"] == kind])
    print(f"\nSaved stage3_* files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
