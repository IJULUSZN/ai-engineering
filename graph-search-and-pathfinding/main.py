"""CLI entry point for Graph Search and Graph Theory demonstrations."""

import os

from graph_theory import (
    connected_components,
    degree,
    find_eulerian_circuit,
    has_cycle,
    has_eulerian_circuit,
    has_hamiltonian_circuit,
    is_connected,
)
from search import (
    Graph,
    GraphProblem,
    astar_search,
    breadth_first_search,
    build_romania_map,
    depth_first_search,
    greedy_best_first_search,
    uniform_cost_search,
)
from visualize import draw_map_with_path


def main() -> None:
    romania_map = build_romania_map()
    problem = GraphProblem("Arad", "Bucharest", romania_map)

    print("=== 1. Route-Finding Comparison (Arad -> Bucharest) ===")
    algorithms = [
        ("BFS", breadth_first_search(problem)),
        ("DFS", depth_first_search(problem)),
        ("UCS", uniform_cost_search(problem)),
        ("Greedy", greedy_best_first_search(problem, problem.h)),
        ("A*", astar_search(problem, problem.h)),
    ]
    for name, node in algorithms:
        if node is not None:
            print(f"  {name:7s} | cost={node.path_cost:4} | path={' -> '.join(node.solution())}")

    astar_node = algorithms[-1][1]
    if astar_node is not None:
        out_img = os.path.join(os.path.dirname(__file__), "outputs", "astar_romania_path.png")
        draw_map_with_path(
            romania_map,
            astar_node.solution(),
            title="A* Optimal Route: Arad -> Bucharest",
            output_path=out_img,
            show=False,
        )
        print(f"\nSaved visualization to {out_img}")

    print("\n=== 2. Graph Theory Diagnostics ===")
    total_degree = sum(degree(romania_map, v) for v in romania_map.nodes())
    print(f"  Sum of degrees: {total_degree} (edges = {total_degree // 2})")
    print(f"  Romania map connected: {is_connected(romania_map)}")
    print(f"  Romania map components: {len(connected_components(romania_map))}")
    print(f"  Romania map has cycle: {has_cycle(romania_map)}")
    print(f"  Romania map has Eulerian circuit: {has_eulerian_circuit(romania_map)}")
    print(f"  Romania map has Hamiltonian circuit from Arad: {has_hamiltonian_circuit(romania_map, 'Arad')}")

    bowtie = Graph(dict(A=dict(B=1, C=1), B=dict(C=1), C=dict(D=1, E=1), D=dict(E=1)))
    print(f"  Bowtie Eulerian circuit: {find_eulerian_circuit(bowtie)}")


if __name__ == "__main__":
    main()
