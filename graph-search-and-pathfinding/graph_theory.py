"""Classical undirected graph-theory algorithms."""

from collections import deque
from typing import List, Optional, Set

from search import Graph


def degree(graph: Graph, vertex: str) -> int:
    """Return the number of edges incident to `vertex`."""
    return len(graph.get(vertex))


def is_connected(graph: Graph) -> bool:
    """Return True iff every vertex in `graph` is reachable from every other vertex."""
    nodes = graph.nodes()
    if not nodes:
        return True
    start = nodes[0]
    visited = {start}
    frontier = deque([start])

    while frontier:
        current = frontier.popleft()
        for neighbor in graph.get(current):
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.append(neighbor)

    return len(visited) == len(nodes)


def connected_components(graph: Graph) -> List[Set[str]]:
    """Return a list of vertex sets, one per connected component."""
    unvisited = set(graph.nodes())
    components: List[Set[str]] = []

    while unvisited:
        start = next(iter(unvisited))
        component: Set[str] = set()
        frontier = [start]

        while frontier:
            current = frontier.pop()
            if current in component:
                continue
            component.add(current)
            unvisited.discard(current)
            for neighbor in graph.get(current):
                if neighbor not in component:
                    frontier.append(neighbor)

        components.append(component)

    return components


def has_cycle(graph: Graph) -> bool:
    """Return True iff the undirected graph contains at least one cycle."""
    visited: Set[str] = set()

    def dfs(node: str, parent: Optional[str]) -> bool:
        visited.add(node)
        for neighbor in graph.get(node):
            if neighbor not in visited:
                if dfs(neighbor, node):
                    return True
            elif neighbor != parent:
                return True
        return False

    for node in graph.nodes():
        if node not in visited:
            if dfs(node, None):
                return True
    return False


def has_eulerian_circuit(graph: Graph) -> bool:
    """Return True iff `graph` is connected and every vertex has even degree."""
    return bool(graph.nodes()) and is_connected(graph) and all(
        degree(graph, v) % 2 == 0 for v in graph.nodes()
    )


def find_eulerian_circuit(graph: Graph) -> List[str]:
    """Build an Eulerian circuit using Hierholzer's algorithm."""
    if not has_eulerian_circuit(graph):
        raise ValueError("Graph does not have an Eulerian circuit.")

    adj = {v: list(graph.get(v).keys()) for v in graph.nodes()}
    start = graph.nodes()[0]
    stack = [start]
    circuit: List[str] = []

    while stack:
        current = stack[-1]
        if adj[current]:
            neighbor = adj[current].pop()
            adj[neighbor].remove(current)
            stack.append(neighbor)
        else:
            circuit.append(stack.pop())

    circuit.reverse()
    return circuit


def has_hamiltonian_circuit(graph: Graph, start: Optional[str] = None) -> bool:
    """Return True iff `graph` has a Hamiltonian circuit starting/ending at `start`."""
    nodes = graph.nodes()
    if not nodes:
        return False
    if start is None:
        start = nodes[0]
    n = len(nodes)

    def backtrack(path: List[str], visited: Set[str]) -> bool:
        if len(path) == n:
            return start in graph.get(path[-1])

        for neighbor in graph.get(path[-1]):
            if neighbor not in visited:
                path.append(neighbor)
                visited.add(neighbor)
                if backtrack(path, visited):
                    return True
                path.pop()
                visited.remove(neighbor)
        return False

    return backtrack([start], {start})
