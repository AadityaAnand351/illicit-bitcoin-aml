"""Things every stage needs: folders, label meanings, data loading, the split.

Keeping these in one place means every model is trained and tested on exactly
the same transactions, so their scores can be compared fairly.
"""
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.datasets import EllipticBitcoinDataset

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "elliptic"
OUTPUT_DIR = PROJECT_DIR / "outputs"

LICIT, ILLICIT, UNKNOWN = 0, 1, 2

# Inclusive time-step ranges for each split.
SPLITS = {"train": (1, 29), "val": (30, 34), "test": (35, 49)}


def load_data():
    """Return the graph, with time_step and our own split masks attached.

    data.x          [203769, 165]  features, one row per transaction
    data.edge_index [2, 234355]    payments: row 0 = from, row 1 = to
    data.y          [203769]       1 = illicit, 0 = licit, 2 = unknown
    data.time_step  [203769]       1..49
    data.train_mask / val_mask / test_mask: labelled nodes in each period
    """
    print("Loading data (the first run downloads it, which can take a while)...")
    dataset = EllipticBitcoinDataset(root=str(DATA_DIR))
    data = dataset[0]
    raw_dir = Path(dataset.raw_dir)

    # The CSV has no header: column 0 = transaction id, column 1 = time step.
    # The loader keeps the CSV's row order, so row i here is node i.
    ids_and_time = pd.read_csv(
        raw_dir / "elliptic_txs_features.csv",
        header=None,
        usecols=[0, 1],
        names=["txId", "time_step"],
    )

    # The loader takes labels from a second file and assumes its rows are in
    # the same order. If they weren't, every label would be wrong, so check.
    class_ids = pd.read_csv(raw_dir / "elliptic_txs_classes.csv", usecols=["txId"])
    if not ids_and_time["txId"].equals(class_ids["txId"]):
        raise ValueError("Feature and label files list transactions in different orders.")
    if len(ids_and_time) != data.num_nodes:
        raise ValueError("The raw CSV and the loaded graph have different sizes.")

    data.time_step = torch.tensor(ids_and_time["time_step"].to_numpy(), dtype=torch.long)

    # Replace the loader's masks (train = 1-34, no validation) with ours.
    # Unknown nodes stay in the graph but are never in a mask, so they can
    # never reach the loss or the metrics.
    labelled = data.y != UNKNOWN
    for name, (first, last) in SPLITS.items():
        in_period = (data.time_step >= first) & (data.time_step <= last)
        data[f"{name}_mask"] = in_period & labelled

    return data
