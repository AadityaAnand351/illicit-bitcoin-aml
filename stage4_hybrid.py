"""Stage 4: random forest on the original features + GNN embeddings."""
import json

import numpy as np
import pandas as pd
import torch

from common import OUTPUT_DIR
from stage2_baseline import (
    N_TREES,
    SEEDS,
    choose_params,
    illicit_probability,
    illicit_scores,
    to_labels,
    train_forest,
)
from stage3_gnn import DEVICE, GNN, prepare_graph, print_summary


def choose_gnn():
    """Pick the GNN with the better validation F1 (not test)."""
    results = pd.read_csv(OUTPUT_DIR / "stage3_results.csv")
    val = results[results["split"] == "val"]
    return val.groupby("model")["f1"].mean().idxmax()


@torch.no_grad()
def get_embeddings(kind, checkpoint, state, data):
    """Rebuild a trained GNN and return its 128 numbers per transaction."""
    model = GNN(kind, data.num_features, checkpoint["params"]["dropout"]).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model.embed(data.x, data.edge_index).cpu().numpy()


def main():
    data = prepare_graph()
    features, y = data.x.cpu().numpy(), data.y.cpu().numpy()
    masks = {name: data[f"{name}_mask"].cpu().numpy() for name in ("train", "val", "test")}

    kind = choose_gnn()
    checkpoint = torch.load(OUTPUT_DIR / "stage3_models.pt", map_location=DEVICE)[kind]
    print(f"\nUsing {kind} embeddings (best validation F1)")

    # One hybrid table per seed: 165 original columns + 128 embedding columns.
    def hybrid_table(seed_index):
        state = checkpoint["states"][seed_index]
        return np.hstack([features, get_embeddings(kind, checkpoint, state, data)])

    # Same settings search as stage 2, so the comparison is fair.
    best_params, search = choose_params(hybrid_table(0), y, masks["train"], masks["val"])
    search.to_csv(OUTPUT_DIR / "stage4_validation_search.csv", index=False)
    (OUTPUT_DIR / "stage4_best_params.json").write_text(
        json.dumps({"gnn": kind, "n_estimators": N_TREES, **best_params}, indent=2)
    )
    print(f"\nChosen: {best_params}")

    # The settings are now fixed, so we can look at the test scores.
    rows, all_probs, embedding_share = [], [], []
    for i, seed in enumerate(SEEDS):
        print(f"Final hybrid, seed {seed}...", flush=True)
        x = hybrid_table(i)  # GNN seed i is paired with forest seed i
        forest = train_forest(x[masks["train"]], y[masks["train"]], best_params, seed)
        embedding_share.append(forest.feature_importances_[features.shape[1]:].sum())
        probs = illicit_probability(forest, x)
        all_probs.append(probs)
        for split in ("val", "test"):
            mask = masks[split]
            scores = illicit_scores(y[mask], to_labels(probs[mask]))
            rows.append({"seed": seed, "split": split, **scores})

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "stage4_results.csv", index=False)
    np.savez_compressed(
        OUTPUT_DIR / "stage4_hybrid_probs.npz",
        probs=np.stack(all_probs).astype(np.float32),
        seeds=np.array(SEEDS),
    )

    print(f"\nShare of the forest's importance on embeddings: {np.mean(embedding_share):.0%}")
    print(f"\n=== Illicit class, mean +/- std over {len(SEEDS)} seeds ===")
    print_summary("Random forest", pd.read_csv(OUTPUT_DIR / "stage2_results.csv"))
    gnn_results = pd.read_csv(OUTPUT_DIR / "stage3_results.csv")
    for name, part in gnn_results.groupby("model"):
        print_summary(name, part)
    print_summary("Hybrid", results)
    print(f"\nSaved stage4_* files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
