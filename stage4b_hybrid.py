"""Stage 4b (follow-up): random forest + one honest GNN prediction.

"Honest" means that every training transaction is judged by a GNN that never
saw its label, so the forest learns how far the GNN can really be trusted.
Run stage3b_gnn.py first: this script reuses its winning design.
"""
import json

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import to_undirected

from common import OUTPUT_DIR, load_data
from stage2_baseline import (
    SEEDS,
    illicit_probability,
    illicit_scores,
    to_labels,
    train_forest,
)
from stage3_gnn import DEVICE
from stage3b_gnn import labelled_between, predict, scale, train_gnn

N_GROUPS = 5


def honest_gnn_column(data, params, n_epochs, last_step, seed):
    """One P(illicit) per transaction, from GNNs not trained on its label."""
    x = scale(data, last_step)
    labelled = labelled_between(data, 1, last_step)
    later = (data.time_step > last_step).cpu().numpy()
    column = np.zeros(data.num_nodes, dtype=np.float32)

    # Groups are blocks of whole time steps, for example 1-6, 7-12, ...
    for group in np.array_split(np.arange(1, last_step + 1), N_GROUPS):
        first, last = int(group[0]), int(group[-1])
        held_out = (data.time_step >= first) & (data.time_step <= last)
        model, _, _ = train_gnn(
            params, data, x, labelled & ~held_out, seed, epochs=n_epochs
        )
        probs = predict(model, x, data.edge_index)

        inside = held_out.cpu().numpy()
        column[inside] = probs[inside]
        # No GNN saw the later steps, so average all five opinions there.
        column[later] += probs[later] / N_GROUPS
    return column


def show(name, results):
    for split in results["split"].unique():
        part = results[results["split"] == split]
        summary = "  ".join(
            f"{metric} {part[metric].mean():.3f} +/- {part[metric].std():.3f}"
            for metric in ("precision", "recall", "f1")
        )
        print(f"{name:<8} {split:<5} {summary}")


def compare(title, forest, hybrid):
    print(f"\n=== {title}, mean +/- std over {len(SEEDS)} seeds ===")
    show("Forest", forest)
    show("Hybrid", hybrid)
    forest_f1 = forest[forest["split"] == "test"].set_index("seed")["f1"]
    hybrid_f1 = hybrid[hybrid["split"] == "test"].set_index("seed")["f1"]
    change = hybrid_f1 - forest_f1
    print(
        f"Test F1 change from adding the GNN: {change.mean():+.3f} "
        f"(better in {(change > 0).sum()} of {len(SEEDS)} seeds)"
    )


def main():
    print(f"Using device: {DEVICE}", flush=True)
    data = load_data()
    raw_x, y = data.x.numpy(), data.y.numpy()
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    data = data.to(DEVICE)

    checkpoint = torch.load(OUTPUT_DIR / "stage3b_models.pt", map_location="cpu")
    gnn_params = checkpoint["params"]
    n_epochs = int(np.median(checkpoint["epochs"]))
    print(f"GNN design from stage 3b: {gnn_params}, {n_epochs} epochs", flush=True)

    # Same forest settings as stage 2, so the only change is the extra column.
    forest_params = json.loads((OUTPUT_DIR / "stage2_best_params.json").read_text())
    forest_params.pop("n_estimators")  # train_forest already sets this

    val = labelled_between(data, 30, 34).cpu().numpy()
    test = labelled_between(data, 35, 49).cpu().numpy()
    rows, saved = [], {}

    for last_step in (29, 34):
        name = f"hybrid_1_{last_step}"
        train = labelled_between(data, 1, last_step).cpu().numpy()
        # Steps 30-34 only count as validation when we didn't train on them.
        splits = {"val": val, "test": test} if last_step == 29 else {"test": test}
        columns, all_probs, honest_f1, importance = [], [], [], []
        print(f"\n=== Building the hybrid on steps 1-{last_step} ===", flush=True)

        for seed in SEEDS:
            column = honest_gnn_column(data, gnn_params, n_epochs, last_step, seed)
            x = np.column_stack([raw_x, column])  # 165 features + 1 GNN opinion
            forest = train_forest(x[train], y[train], forest_params, seed)
            probs = illicit_probability(forest, x)

            columns.append(column)
            all_probs.append(probs)
            honest_f1.append(illicit_scores(y[train], to_labels(column[train]))["f1"])
            importance.append(forest.feature_importances_[-1])
            for split, mask in splits.items():
                scores = illicit_scores(y[mask], to_labels(probs[mask]))
                rows.append({"model": name, "seed": seed, "split": split, **scores})
            print(f"Seed {seed} done", flush=True)

        saved[name] = np.stack(all_probs).astype(np.float32)
        saved[f"gnn_column_1_{last_step}"] = np.stack(columns)
        print(f"Honest GNN F1 on the training steps: {np.mean(honest_f1):.3f}")
        print(f"Forest's importance on the GNN column: {np.mean(importance):.0%}")

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "stage4b_results.csv", index=False)
    np.savez_compressed(OUTPUT_DIR / "stage4b_probs.npz", **saved)

    forest_29 = pd.read_csv(OUTPUT_DIR / "stage2_results.csv")
    stage3b = pd.read_csv(OUTPUT_DIR / "stage3b_results.csv")
    forest_34 = stage3b[stage3b["model"] == "forest_1_34"]
    compare("Trained on 1-29", forest_29, results[results["model"] == "hybrid_1_29"])
    compare("Trained on 1-34", forest_34, results[results["model"] == "hybrid_1_34"])
    print(f"\nSaved stage4b_* files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
