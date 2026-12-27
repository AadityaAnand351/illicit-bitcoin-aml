"""Stage 2: random forest on the 165 features, ignoring the payment graph."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import ParameterGrid

from common import ILLICIT, LICIT, OUTPUT_DIR, load_data

SEEDS = [0, 1, 2, 3, 4]
N_TREES = 300
THRESHOLD = 0.5  # flag a transaction if P(illicit) is at least this

# 2 x 2 x 2 = 8 combinations, compared on the validation steps.
PARAM_GRID = {
    "max_features": ["sqrt", 0.2],  # features each split may look at
    "min_samples_leaf": [1, 5],  # bigger = simpler trees, less memorising
    "class_weight": [None, "balanced_subsample"],  # weight illicit higher or not
}


def illicit_scores(y_true, y_pred):
    """Precision, recall and F1 for the illicit class only."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[ILLICIT], average=None, zero_division=0
    )
    return {"precision": precision[0], "recall": recall[0], "f1": f1[0]}


def train_forest(x, y, params, seed):
    forest = RandomForestClassifier(
        n_estimators=N_TREES, n_jobs=-1, random_state=seed, **params
    )
    return forest.fit(x, y)


def illicit_probability(forest, x):
    column = list(forest.classes_).index(ILLICIT)
    return forest.predict_proba(x)[:, column]


def to_labels(probability):
    return np.where(probability >= THRESHOLD, ILLICIT, LICIT)


def choose_params(x, y, train, val):
    """Try every combination and keep the best validation F1. Never sees test."""
    rows, best_f1, best_params = [], -1.0, None
    grid = list(ParameterGrid(PARAM_GRID))
    print(f"\n=== Trying {len(grid)} settings on validation (steps 30-34) ===", flush=True)
    for i, params in enumerate(grid, start=1):
        forest = train_forest(x[train], y[train], params, seed=SEEDS[0])
        scores = illicit_scores(y[val], to_labels(illicit_probability(forest, x[val])))
        rows.append({**params, **scores})
        print(f"[{i}/{len(grid)}] F1 {scores['f1']:.3f}  {params}", flush=True)
        if scores["f1"] > best_f1:
            best_f1, best_params = scores["f1"], params
    return best_params, pd.DataFrame(rows).sort_values("f1", ascending=False)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    x, y = data.x.numpy(), data.y.numpy()
    masks = {name: data[f"{name}_mask"].numpy() for name in ("train", "val", "test")}

    best_params, search = choose_params(x, y, masks["train"], masks["val"])
    search.to_csv(OUTPUT_DIR / "stage2_validation_search.csv", index=False)
    (OUTPUT_DIR / "stage2_best_params.json").write_text(
        json.dumps({"n_estimators": N_TREES, **best_params}, indent=2)
    )
    print(f"\nChosen: {best_params}")

    # The settings are now fixed. Only from here on do we look at test scores.
    rows, all_probs = [], []
    for seed in SEEDS:
        print(f"Final model, seed {seed}...", flush=True)
        forest = train_forest(x[masks["train"]], y[masks["train"]], best_params, seed)
        probs = illicit_probability(forest, x)  # every node, including unknown
        all_probs.append(probs)
        for split in ("val", "test"):
            mask = masks[split]
            scores = illicit_scores(y[mask], to_labels(probs[mask]))
            rows.append({"seed": seed, "split": split, **scores})

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "stage2_results.csv", index=False)
    np.savez_compressed(
        OUTPUT_DIR / "stage2_rf_probs.npz",
        probs=np.stack(all_probs).astype(np.float32),  # shape [seeds, nodes]
        seeds=np.array(SEEDS),
    )

    print(f"\n=== Random forest, illicit class, mean +/- std over {len(SEEDS)} seeds ===")
    for split in ("val", "test"):
        part = results[results["split"] == split]
        summary = "  ".join(
            f"{metric} {part[metric].mean():.3f} +/- {part[metric].std():.3f}"
            for metric in ("precision", "recall", "f1")
        )
        print(f"{split:<5} {summary}")
    print(f"\nSaved stage2_* files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
