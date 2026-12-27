"""Stage 3b (follow-up): a better GraphSAGE, chosen on several time periods."""
import copy
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import ParameterGrid
from torch import nn
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected

from common import ILLICIT, OUTPUT_DIR, UNKNOWN, load_data
from stage2_baseline import (
    SEEDS,
    illicit_probability as forest_probability,
    illicit_scores,
    train_forest,
)
from stage3_gnn import DEVICE, print_summary

HIDDEN = 128
DROPOUT = 0.5  # stage 3's validation winners
ILLICIT_WEIGHT = 3.0
MAX_EPOCHS = 600  # higher than before, because lower learning rates need longer
PATIENCE = 50
SEARCH_SEEDS = [0, 1]

# (last training step, first validation step, last validation step)
FOLDS = [(19, 20, 24), (24, 25, 29), (29, 30, 34)]

# skip=False, norm=False, lr=0.003 is the original stage 3 model.
PARAM_GRID = {"skip": [False, True], "norm": [False, True], "lr": [0.003, 0.001]}


class BetterSAGE(nn.Module):
    def __init__(self, in_features, skip, norm):
        super().__init__()
        self.conv1 = SAGEConv(in_features, HIDDEN)
        self.conv2 = SAGEConv(HIDDEN, HIDDEN)
        self.norm1 = nn.LayerNorm(HIDDEN) if norm else nn.Identity()
        self.norm2 = nn.LayerNorm(HIDDEN) if norm else nn.Identity()
        self.skip = skip
        self.out = nn.Linear(HIDDEN + (in_features if skip else 0), 2)

    def embed(self, x, edge_index):
        h = F.relu(self.norm1(self.conv1(x, edge_index)))
        h = F.dropout(h, DROPOUT, self.training)
        return F.relu(self.norm2(self.conv2(h, edge_index)))

    def forward(self, x, edge_index):
        h = F.dropout(self.embed(x, edge_index), DROPOUT, self.training)
        if self.skip:  # hand the original features straight to the last layer
            h = torch.cat([h, x], dim=1)
        return self.out(h)


def labelled_between(data, first, last):
    """True for labelled transactions in these time steps (inclusive)."""
    in_period = (data.time_step >= first) & (data.time_step <= last)
    return in_period & (data.y != UNKNOWN)


def scale(data, last_train_step):
    """Scale features using the training period only."""
    train_x = data.x[data.time_step <= last_train_step]
    std = train_x.std(dim=0)
    std[std < 1e-6] = 1.0  # avoid dividing by zero for constant features
    return (data.x - train_x.mean(dim=0)) / std


@torch.no_grad()
def predict(model, x, edge_index):
    model.eval()
    return model(x, edge_index).softmax(dim=1)[:, ILLICIT].cpu().numpy()


def score(probs, data, mask):
    mask = mask.cpu().numpy()
    return illicit_scores(data.y.cpu().numpy()[mask], (probs[mask] >= 0.5).astype(int))


def train_gnn(params, data, x, train_mask, seed, val_mask=None, epochs=MAX_EPOCHS):
    """With val_mask: stop early and keep the best epoch. Without: run all epochs."""
    torch.manual_seed(seed)
    model = BetterSAGE(x.shape[1], params["skip"], params["norm"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=5e-4)
    class_weights = torch.tensor([1.0, ILLICIT_WEIGHT], device=DEVICE)
    best_f1, best_epoch, best_state = -1.0, 0, None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, data.edge_index)  # every node passes messages...
        loss = F.cross_entropy(  # ...but only labelled training nodes are marked
            logits[train_mask], data.y[train_mask], weight=class_weights
        )
        loss.backward()
        optimizer.step()

        if val_mask is None:
            continue
        val_f1 = score(predict(model, x, data.edge_index), data, val_mask)["f1"]
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1, best_epoch


def choose_params(data):
    """Highest F1 averaged over three validation periods. Never sees test."""
    folds = [
        (scale(data, end), labelled_between(data, 1, end), labelled_between(data, first, last))
        for end, first, last in FOLDS
    ]
    grid, rows = list(ParameterGrid(PARAM_GRID)), []
    print(f"\n=== Trying {len(grid)} settings on {len(FOLDS)} validation periods ===", flush=True)
    for i, params in enumerate(grid, start=1):
        fold_f1 = [
            np.mean([train_gnn(params, data, x, tr, s, va)[1] for s in SEARCH_SEEDS])
            for x, tr, va in folds
        ]
        row = {**params, "mean_f1": np.mean(fold_f1)}
        row.update({f"f1_{a}_{b}": f1 for (_, a, b), f1 in zip(FOLDS, fold_f1)})
        rows.append(row)
        per_fold = " ".join(f"{f1:.3f}" for f1 in fold_f1)
        print(f"[{i}/{len(grid)}] mean F1 {np.mean(fold_f1):.3f} ({per_fold})  {params}", flush=True)
    best = int(np.argmax([row["mean_f1"] for row in rows]))
    return grid[best], pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Using device: {DEVICE}", flush=True)
    data = load_data()
    raw_x, y = data.x.numpy(), data.y.numpy()  # unscaled copy for the forest
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    data = data.to(DEVICE)

    params, search = choose_params(data)
    search.to_csv(OUTPUT_DIR / "stage3b_validation_search.csv", index=False)
    print(f"\nChosen: {params}", flush=True)

    # Settings are fixed from here on, so we can look at the test scores.
    val, test = labelled_between(data, 30, 34), labelled_between(data, 35, 49)
    rows, epochs, states = [], [], []
    probs = {"sage_1_29": [], "sage_1_34": [], "forest_1_34": []}

    def record(name, seed, split, p, mask):
        rows.append({"model": name, "seed": seed, "split": split, **score(p, data, mask)})

    # A: train on 1-29 and stop early on 30-34, exactly like stage 3.
    x, train = scale(data, 29), labelled_between(data, 1, 29)
    for seed in SEEDS:
        model, _, epoch = train_gnn(params, data, x, train, seed, val)
        p = predict(model, x, data.edge_index)
        probs["sage_1_29"].append(p)
        states.append({k: v.cpu() for k, v in model.state_dict().items()})
        epochs.append(epoch)
        record("sage_1_29", seed, "val", p, val)
        record("sage_1_29", seed, "test", p, test)
        print(f"SAGE 1-29, seed {seed}: best epoch {epoch}", flush=True)

    # B: retrain on 1-34. No validation data is left for early stopping, so
    # use the typical best epoch from A.
    n_epochs = int(np.median(epochs))
    print(f"\nRetraining on steps 1-34 for {n_epochs} epochs", flush=True)
    x, train = scale(data, 34), labelled_between(data, 1, 34)
    for seed in SEEDS:
        model, _, _ = train_gnn(params, data, x, train, seed, epochs=n_epochs)
        p = predict(model, x, data.edge_index)
        probs["sage_1_34"].append(p)
        record("sage_1_34", seed, "test", p, test)
        print(f"SAGE 1-34, seed {seed} done", flush=True)

    # The forest gets the same extra data, with its stage 2 settings.
    forest_params = json.loads((OUTPUT_DIR / "stage2_best_params.json").read_text())
    forest_params.pop("n_estimators")  # train_forest already sets this
    train = train.cpu().numpy()
    for seed in SEEDS:
        forest = train_forest(raw_x[train], y[train], forest_params, seed)
        p = forest_probability(forest, raw_x)
        probs["forest_1_34"].append(p)
        record("forest_1_34", seed, "test", p, test)
        print(f"Forest 1-34, seed {seed} done", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "stage3b_results.csv", index=False)
    np.savez_compressed(
        OUTPUT_DIR / "stage3b_probs.npz",
        **{name: np.stack(p).astype(np.float32) for name, p in probs.items()},
    )
    torch.save(
        {"params": params, "seeds": SEEDS, "epochs": epochs, "states": states},
        OUTPUT_DIR / "stage3b_models.pt",
    )

    old_gnn = pd.read_csv(OUTPUT_DIR / "stage3_results.csv")
    print(f"\n=== Trained on 1-29, mean +/- std over {len(SEEDS)} seeds ===")
    print_summary("Forest", pd.read_csv(OUTPUT_DIR / "stage2_results.csv"))
    print_summary("Old SAGE", old_gnn[old_gnn["model"] == "SAGE"])
    print_summary("New SAGE", results[results["model"] == "sage_1_29"])

    print("\n=== Trained on 1-34 (test only) ===")
    for label, name in [("Forest", "forest_1_34"), ("New SAGE", "sage_1_34")]:
        part = results[results["model"] == name]
        summary = "  ".join(
            f"{metric} {part[metric].mean():.3f} +/- {part[metric].std():.3f}"
            for metric in ("precision", "recall", "f1")
        )
        print(f"{label:<14} test  {summary}")
    print(f"\nSaved stage3b_* files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
