"""Stage 6: follow payments through a chain of flagged transactions and draw it."""
import matplotlib

matplotlib.use("Agg")  # save plots to a file; no window needed
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import DATA_DIR, ILLICIT, LICIT, OUTPUT_DIR, SPLITS, UNKNOWN, load_data
from stage2_baseline import THRESHOLD

MAX_NEIGHBOURS = 4  # surrounding transactions drawn per chain member
PER_ROW = 10  # long chains wrap onto a new row
CHAIN_SIZE, NEIGHBOUR_SIZE = 650, 170
DARK = "#191919"
STYLES = {  # true label: (name, colour, shape)
    ILLICIT: ("illicit", "#eb6834", "s"),
    LICIT: ("licit", "#2a78d6", "o"),
    UNKNOWN: ("unknown", "#c4c4c4", "D"),
}


def find_chain(flagged_graph, y):
    """The directed chain with the most labelled members, then the longest.

    We only use WHETHER a transaction has a label, never which label it is.
    That way we can check the chain without picking one we know is right.
    """
    best, previous = {}, {}
    for node in nx.topological_sort(flagged_graph):  # payers come before payees
        parent = max(flagged_graph.predecessors(node), key=best.get, default=None)
        labelled, length = best[parent] if parent is not None else (0, 0)
        best[node] = (labelled + int(y[node] != UNKNOWN), length + 1)
        previous[node] = parent

    node, chain = max(best, key=best.get), []
    while node is not None:  # walk back from the end of the chain to its start
        chain.append(node)
        node = previous[node]
    return chain[::-1]


def lay_out(graph, chain, flagged, y):
    """Chain in rows, with a few neighbours around each member."""
    positions = {}
    for i, node in enumerate(chain):
        row, column = divmod(i, PER_ROW)
        if row % 2 == 1:  # go back the other way, so the rows join up
            column = PER_ROW - 1 - column
        positions[node] = (2.0 * column, -3.4 * row)

    corners = [(-0.6, 1.0), (0.6, 1.0), (-0.6, -1.0), (0.6, -1.0)][:MAX_NEIGHBOURS]
    all_neighbours = set()
    for node in chain:
        neighbours = set(graph.predecessors(node)) | set(graph.successors(node))
        neighbours -= set(chain)
        all_neighbours |= neighbours
        # Show flagged neighbours first, then labelled ones.
        ordered = sorted(
            neighbours - positions.keys(),
            key=lambda n: (not flagged[n], y[n] == UNKNOWN, n),
        )
        x0, y0 = positions[node]
        for neighbour, (dx, dy) in zip(ordered, corners):
            positions[neighbour] = (x0 + dx, y0 + dy)

    hidden = len(all_neighbours - positions.keys())
    return positions, hidden


def draw(graph, chain, positions, flagged, y, step, path):
    rows = (len(chain) - 1) // PER_ROW + 1
    columns = min(len(chain), PER_ROW)
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * columns), 3 * rows + 1.5))

    chain_edges = list(zip(chain, chain[1:]))
    in_chain = set(chain)
    other_edges = [
        (a, b)
        for a, b in graph.subgraph(positions).edges
        if (a, b) not in set(chain_edges) and (a in in_chain or b in in_chain)
    ]
    nx.draw_networkx_edges(
        graph, positions, edgelist=other_edges, ax=ax, edge_color="#b0b0b0",
        width=1, arrowsize=9, node_size=NEIGHBOUR_SIZE,
        connectionstyle="arc3,rad=0.12",
    )
    nx.draw_networkx_edges(
        graph, positions, edgelist=chain_edges, ax=ax, edge_color=DARK,
        width=2.5, arrowsize=18, node_size=CHAIN_SIZE,
    )

    # Fill and shape = true label. Dark outline = flagged by the model.
    for label, (_, color, shape) in STYLES.items():
        for is_chain, size in [(False, NEIGHBOUR_SIZE), (True, CHAIN_SIZE)]:
            nodes = [n for n in positions if y[n] == label and (n in in_chain) == is_chain]
            if nodes:
                nx.draw_networkx_nodes(
                    graph, positions, nodelist=nodes, ax=ax, node_color=color,
                    node_shape=shape, node_size=size,
                    edgecolors=[DARK if flagged[n] else "white" for n in nodes],
                    linewidths=2,
                )
    nx.draw_networkx_labels(
        graph, positions, labels={n: i for i, n in enumerate(chain, start=1)},
        ax=ax, font_size=10, font_color=DARK,
    )

    legend = [
        Line2D([], [], marker=shape, color="none", markerfacecolor=color,
               markeredgecolor="white", markersize=11, label=f"Truth: {name}")
        for name, color, shape in STYLES.values()
    ]
    legend.append(
        Line2D([], [], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=DARK, markeredgewidth=2, markersize=11,
               label="Dark outline: flagged")
    )
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False)
    ax.set_title(
        f"Chain of {len(chain)} flagged transactions in time step {step} "
        "(arrows show the direction of payment)", loc="left", fontsize=12,
    )
    ax.margins(0.08)
    ax.axis("off")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    data = load_data()
    y, time_step = data.y.numpy(), data.time_step.numpy()

    # The best model's opinion, averaged over its five seeds.
    probs = np.load(OUTPUT_DIR / "stage4b_probs.npz")["hybrid_1_34"].mean(axis=0)
    first, last = SPLITS["test"]
    in_test = (time_step >= first) & (time_step <= last)
    flagged = in_test & (probs >= THRESHOLD)

    # Keep payment directions, and only look at the test period.
    edges = data.edge_index.t().numpy()
    graph = nx.DiGraph()
    graph.add_nodes_from(np.flatnonzero(in_test).tolist())
    graph.add_edges_from(edges[in_test[edges[:, 0]]].tolist())
    flagged_graph = graph.subgraph(np.flatnonzero(flagged).tolist())

    print("\n=== Flagged transactions in the test steps ===")
    print(f"Flagged: {int(flagged.sum()):,}")
    for label, (name, _, _) in STYLES.items():
        print(f"  truly {name:<8} {int((flagged & (y == label)).sum()):>6,}")
    groups = [len(g) for g in nx.weakly_connected_components(flagged_graph)]
    print(f"Connected groups of 2 or more: {sum(size > 1 for size in groups):,}")
    print(f"Largest group: {max(groups):,} transactions")

    chain = find_chain(flagged_graph, y)
    step = int(time_step[chain[0]])
    tx_ids = pd.read_csv(
        DATA_DIR / "raw" / "elliptic_txs_features.csv", header=None, usecols=[0]
    )[0].to_numpy()
    table = pd.DataFrame(
        {
            "position": range(1, len(chain) + 1),
            "txId": tx_ids[chain],
            "probability": probs[chain].round(3),
            "true_label": [STYLES[int(y[n])][0] for n in chain],
            "paid_by": [graph.in_degree(n) for n in chain],
            "pays_to": [graph.out_degree(n) for n in chain],
        }
    )
    table.to_csv(OUTPUT_DIR / "stage6_chain.csv", index=False)
    print(f"\n=== The chain: {len(chain)} transactions in time step {step} ===")
    print(table.to_string(index=False))

    positions, hidden = lay_out(graph, chain, flagged, y)
    draw(graph, chain, positions, flagged, y, step, OUTPUT_DIR / "stage6_chain.png")
    print(f"\nNeighbours left out of the drawing to keep it readable: {hidden:,}")
    print(f"Saved stage6_* files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
