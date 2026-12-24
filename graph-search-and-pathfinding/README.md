# Graph Search & Pathfinding

A modular implementation of classical uninformed and informed search algorithms alongside fundamental undirected graph-theory utilities, benchmarked on the AIMA Romania road network.

## Modules

- **`search.py`**: `Graph`, `Problem`, `GraphProblem`, `Node`, and five search strategies:
  - Breadth-First Search (`breadth_first_search`)
  - Depth-First Search (`depth_first_search`)
  - Uniform-Cost Search (`uniform_cost_search`)
  - Greedy Best-First Search (`greedy_best_first_search`)
  - A* Search (`astar_search`) with straight-line distance heuristic
- **`graph_theory.py`**:
  - Vertex degree & Handshake Lemma verification (`degree`)
  - Connectivity & connected components (`is_connected`, `connected_components`)
  - Cycle detection (`has_cycle`)
  - Eulerian circuit detection & Hierholzer's construction (`has_eulerian_circuit`, `find_eulerian_circuit`)
  - Hamiltonian circuit backtracking solver (`has_hamiltonian_circuit`)
- **`visualize.py`**: NetworkX + Matplotlib route highlighter (`draw_map_with_path`).

## Usage

```bash
python main.py
```

## Running Tests

```bash
python -m unittest test_graph_search.py -v
```
