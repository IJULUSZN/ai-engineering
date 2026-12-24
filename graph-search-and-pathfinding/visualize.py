"""NetworkX + Matplotlib visualization for graph search paths."""

import os
from typing import List, Optional

import matplotlib.pyplot as plt
import networkx as nx

from search import Graph


def draw_map_with_path(
    graph: Graph,
    path: List[str],
    title: str = "Search Result",
    output_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Draw `graph` and highlight the vertices and edges in `path`."""
    g_nx = nx.Graph()
    for city in graph.nodes():
        for neighbor, distance in graph.get(city).items():
            g_nx.add_edge(city, neighbor, weight=distance)

    pos = nx.spring_layout(g_nx, seed=42)
    plt.figure(figsize=(14, 10))

    nx.draw_networkx_nodes(g_nx, pos, node_color="lightgray", node_size=900)
    nx.draw_networkx_edges(g_nx, pos, edge_color="gray", width=1.5)
    nx.draw_networkx_labels(g_nx, pos, font_size=9)

    edge_labels = nx.get_edge_attributes(g_nx, "weight")
    nx.draw_networkx_edge_labels(g_nx, pos, edge_labels=edge_labels, font_size=8)

    path_edges = list(zip(path, path[1:]))
    nx.draw_networkx_nodes(g_nx, pos, nodelist=path, node_color="gold", node_size=1000)
    nx.draw_networkx_edges(g_nx, pos, edgelist=path_edges, edge_color="crimson", width=3.5)

    plt.title(title, fontsize=16)
    plt.axis("off")
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close()
