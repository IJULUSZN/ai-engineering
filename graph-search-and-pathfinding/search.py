"""Classical search algorithms and problem representations on weighted graphs."""

from collections import deque
import heapq
import math
from typing import Callable, Dict, List, Optional


class Graph:
    """A weighted graph stored as {node: {neighbor: distance, ...}, ...}.

    Undirected by default: an edge A-B is automatically mirrored as B-A.
    """

    def __init__(self, graph_dict: Optional[Dict[str, Dict[str, float]]] = None, directed: bool = False):
        self.graph_dict: Dict[str, Dict[str, float]] = {
            k: dict(v) for k, v in (graph_dict or {}).items()
        }
        self.directed = directed
        if not directed:
            self._make_undirected()

    def _make_undirected(self) -> None:
        for a in list(self.graph_dict.keys()):
            for b, dist in list(self.graph_dict[a].items()):
                self.graph_dict.setdefault(b, {})[a] = dist

    def get(self, a: str, b: Optional[str] = None):
        neighbors = self.graph_dict.setdefault(a, {})
        return neighbors if b is None else neighbors.get(b)

    def nodes(self) -> List[str]:
        return list(self.graph_dict.keys())


def build_romania_map() -> Graph:
    """Return the Romania road map (AIMA Figure 3.2)."""
    return Graph(
        dict(
            Arad=dict(Zerind=75, Sibiu=140, Timisoara=118),
            Bucharest=dict(Urziceni=85, Pitesti=101, Giurgiu=90, Fagaras=211),
            Craiova=dict(Drobeta=120, Rimnicu=146, Pitesti=138),
            Drobeta=dict(Mehadia=75),
            Eforie=dict(Hirsova=86),
            Fagaras=dict(Sibiu=99),
            Hirsova=dict(Urziceni=98),
            Iasi=dict(Vaslui=92, Neamt=87),
            Lugoj=dict(Timisoara=111, Mehadia=70),
            Oradea=dict(Zerind=71, Sibiu=151),
            Pitesti=dict(Rimnicu=97),
            Rimnicu=dict(Sibiu=80),
            Urziceni=dict(Vaslui=142),
        )
    )


SLD_TO_BUCHAREST: Dict[str, int] = dict(
    Arad=366, Bucharest=0, Craiova=160, Drobeta=242, Eforie=161,
    Fagaras=176, Giurgiu=77, Hirsova=151, Iasi=226, Lugoj=244,
    Mehadia=241, Neamt=234, Oradea=380, Pitesti=100, Rimnicu=193,
    Sibiu=253, Timisoara=329, Urziceni=80, Vaslui=199, Zerind=374,
)


class Problem:
    """Abstract search problem."""

    def __init__(self, initial: str, goal: Optional[str] = None):
        self.initial = initial
        self.goal = goal

    def actions(self, state: str) -> List[str]:
        raise NotImplementedError

    def result(self, state: str, action: str) -> str:
        raise NotImplementedError

    def goal_test(self, state: str) -> bool:
        return state == self.goal

    def path_cost(self, c: float, state1: str, action: str, state2: str) -> float:
        return c + 1


class GraphProblem(Problem):
    """Route-finding problem on a weighted Graph."""

    def __init__(
        self,
        initial: str,
        goal: str,
        graph: Graph,
        heuristics: Optional[Dict[str, float]] = None,
    ):
        super().__init__(initial, goal)
        self.graph = graph
        self.heuristics = heuristics if heuristics is not None else SLD_TO_BUCHAREST

    def actions(self, state: str) -> List[str]:
        return list(self.graph.get(state).keys())

    def result(self, state: str, action: str) -> str:
        return action

    def path_cost(self, c: float, state1: str, action: str, state2: str) -> float:
        edge_cost = self.graph.get(state1, state2)
        return c + (edge_cost if edge_cost is not None else 1)

    def h(self, state: str) -> float:
        return self.heuristics.get(state, 0)


class Node:
    """A node in a search tree."""

    def __init__(
        self,
        state: str,
        parent: Optional["Node"] = None,
        action: Optional[str] = None,
        path_cost: float = 0,
    ):
        self.state = state
        self.parent = parent
        self.action = action
        self.path_cost = path_cost
        self.depth = 0 if parent is None else parent.depth + 1

    def path(self) -> List["Node"]:
        node: Optional[Node] = self
        path_back: List[Node] = []
        while node is not None:
            path_back.append(node)
            node = node.parent
        return list(reversed(path_back))

    def solution(self) -> List[str]:
        return [n.state for n in self.path()]

    def expand(self, problem: Problem) -> List["Node"]:
        children: List[Node] = []
        for action in problem.actions(self.state):
            next_state = problem.result(self.state, action)
            cost = problem.path_cost(self.path_cost, self.state, action, next_state)
            children.append(Node(next_state, self, action, cost))
        return children

    def __repr__(self) -> str:
        return f"<Node {self.state}>"

    def __lt__(self, other: "Node") -> bool:
        return self.path_cost < other.path_cost


def breadth_first_search(problem: Problem) -> Optional[Node]:
    """Graph-search Breadth-First Search (FIFO frontier, goal test on generation)."""
    node = Node(problem.initial)
    if problem.goal_test(node.state):
        return node

    frontier = deque([node])
    explored = set()
    frontier_states = {node.state}

    while frontier:
        node = frontier.popleft()
        frontier_states.remove(node.state)
        explored.add(node.state)

        for child in node.expand(problem):
            if child.state not in explored and child.state not in frontier_states:
                if problem.goal_test(child.state):
                    return child
                frontier.append(child)
                frontier_states.add(child.state)

    return None


def depth_first_search(problem: Problem) -> Optional[Node]:
    """Graph-search Depth-First Search (LIFO stack frontier, goal test on pop)."""
    frontier = [Node(problem.initial)]
    explored = set()

    while frontier:
        node = frontier.pop()
        if problem.goal_test(node.state):
            return node
        if node.state in explored:
            continue
        explored.add(node.state)

        for child in node.expand(problem):
            if child.state not in explored:
                frontier.append(child)

    return None


def uniform_cost_search(problem: Problem) -> Optional[Node]:
    """Dijkstra / Uniform-Cost Search ordered by path cost g(n)."""
    frontier: List[tuple] = []
    counter = 0
    start = Node(problem.initial)
    heapq.heappush(frontier, (start.path_cost, counter, start))
    best_cost: Dict[str, float] = {start.state: start.path_cost}

    while frontier:
        cost, _, node = heapq.heappop(frontier)
        if cost > best_cost.get(node.state, math.inf):
            continue
        if problem.goal_test(node.state):
            return node

        for child in node.expand(problem):
            child_cost = child.path_cost
            if child_cost < best_cost.get(child.state, math.inf):
                best_cost[child.state] = child_cost
                counter += 1
                heapq.heappush(frontier, (child_cost, counter, child))

    return None


def greedy_best_first_search(problem: Problem, h: Callable[[str], float]) -> Optional[Node]:
    """Greedy Best-First Search ordered solely by heuristic h(n)."""
    frontier: List[tuple] = []
    counter = 0
    start = Node(problem.initial)
    heapq.heappush(frontier, (h(start.state), counter, start))
    explored = set()
    frontier_states = {start.state}

    while frontier:
        _, _, node = heapq.heappop(frontier)
        frontier_states.discard(node.state)

        if problem.goal_test(node.state):
            return node
        if node.state in explored:
            continue
        explored.add(node.state)

        for child in node.expand(problem):
            if child.state not in explored and child.state not in frontier_states:
                counter += 1
                heapq.heappush(frontier, (h(child.state), counter, child))
                frontier_states.add(child.state)

    return None


def astar_search(problem: Problem, h: Callable[[str], float]) -> Optional[Node]:
    """A* Search ordered by f(n) = g(n) + h(n)."""
    frontier: List[tuple] = []
    counter = 0
    start = Node(problem.initial)
    heapq.heappush(frontier, (h(start.state) + start.path_cost, counter, start))
    best_cost: Dict[str, float] = {start.state: 0}

    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node.path_cost > best_cost.get(node.state, math.inf):
            continue
        if problem.goal_test(node.state):
            return node

        for child in node.expand(problem):
            new_cost = child.path_cost
            if new_cost < best_cost.get(child.state, math.inf):
                best_cost[child.state] = new_cost
                counter += 1
                priority = new_cost + h(child.state)
                heapq.heappush(frontier, (priority, counter, child))

    return None
