"""Stage 1: how many illicit and licit transactions are in each time step?

Run:    python stage1_explore.py
Writes: outputs/stage1_counts.csv
        outputs/stage1_counts.png
"""
import matplotlib

matplotlib.use("Agg")  # save plots to a file; no window needed
import matplotlib.pyplot as plt
import pandas as pd

from common import ILLICIT, LICIT, OUTPUT_DIR, SPLITS, UNKNOWN, load_data

ILLICIT_COLOR = "#eb6834"
LICIT_COLOR = "#2a78d6"
SHARE_COLOR = "#191919"
SOFT_TEXT = "#666666"
SHUTDOWN_STEP = 42  # last step before the shutdown


def count_per_step(data):
    """One row per time step, one column per label."""
    nodes = pd.DataFrame({"time_step": data.time_step.numpy(), "label": data.y.numpy()})
    counts = pd.crosstab(nodes["time_step"], nodes["label"])
    counts = counts.reindex(columns=[ILLICIT, LICIT, UNKNOWN], fill_value=0)
    counts.columns = ["illicit", "licit", "unknown"]
    labelled = counts["illicit"] + counts["licit"]
    counts["illicit_pct"] = (100 * counts["illicit"] / labelled).round(2)
    return counts


def print_graph_facts(data):
    print("\n=== Graph ===")
    print(f"Transactions (nodes):     {data.num_nodes:,}")
    print(f"Payments (edges):         {data.num_edges:,}")
    print(f"Features per transaction: {data.num_features}")
    for name, label in [("illicit", ILLICIT), ("licit", LICIT), ("unknown", UNKNOWN)]:
        print(f"{name:<8} {int((data.y == label).sum()):>8,}")

    # Does any payment link two different time steps?
    source, target = data.edge_index
    crossing = int((data.time_step[source] != data.time_step[target]).sum())
    print(f"Edges that cross between time steps: {crossing:,}")


def print_split_facts(data):
    print("\n=== Split (labelled transactions only) ===")
    for name, (first, last) in SPLITS.items():
        labels = data.y[data[f"{name}_mask"]]
        illicit = int((labels == ILLICIT).sum())
        print(
            f"{name:<5} steps {first:>2}-{last}: {len(labels):>6,} labelled, "
            f"{illicit:>5,} illicit ({100 * illicit / len(labels):.1f}%)"
        )


def plot_counts(counts, path):
    # Three panels, because licit counts are far bigger than illicit ones: on
    # one shared scale the illicit bars would be nearly invisible.
    panels = [
        ("illicit", "Illicit transactions", ILLICIT_COLOR),
        ("licit", "Licit transactions", LICIT_COLOR),
        ("illicit_pct", "Illicit share of labelled transactions (%)", SHARE_COLOR),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    for ax, (column, title, color) in zip(axes, panels):
        if column == "illicit_pct":
            ax.plot(counts.index, counts[column], color=color, linewidth=2)
        else:
            ax.bar(counts.index, counts[column], color=color, width=0.75)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, counts[column].max() * 1.2)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=SOFT_TEXT, length=0)

        # Dotted lines where train -> val and val -> test change over.
        for name in ("val", "test"):
            ax.axvline(SPLITS[name][0] - 0.5, color=SOFT_TEXT, linewidth=1, linestyle=":")
        ax.axvline(SHUTDOWN_STEP + 0.5, color=SOFT_TEXT, linewidth=1, linestyle="--")

    # Name the regions once, in the empty space at the top of the first panel.
    top = axes[0].get_ylim()[1] * 0.98
    for name, (first, last) in SPLITS.items():
        axes[0].text(first - 0.3, top, name, color=SOFT_TEXT, va="top", fontsize=9)
    axes[0].text(
        SHUTDOWN_STEP + 0.7, top, "after market\nshutdown", color=SOFT_TEXT, va="top", fontsize=9
    )

    axes[-1].set_xlabel("Time step", color=SOFT_TEXT)
    axes[-1].set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49])
    axes[-1].set_xlim(0, 50)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    counts = count_per_step(data)

    print_graph_facts(data)
    print_split_facts(data)
    print("\n=== Counts per time step ===")
    print(counts.to_string())

    counts.to_csv(OUTPUT_DIR / "stage1_counts.csv")
    plot_counts(counts, OUTPUT_DIR / "stage1_counts.png")
    print(f"\nSaved stage1_counts.csv and stage1_counts.png in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
