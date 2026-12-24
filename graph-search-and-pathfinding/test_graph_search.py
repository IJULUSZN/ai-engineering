"""Unit tests for search algorithms and graph theory utilities."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))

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


class TestGraphSearchAndTheory(unittest.TestCase):
    def setUp(self) -> None:
        self.romania = build_romania_map()
        self.problem = GraphProblem("Arad", "Bucharest", self.romania)

    def test_ucs_and_astar_find_optimal_route(self) -> None:
        ucs_node = uniform_cost_search(self.problem)
        astar_node = astar_search(self.problem, self.problem.h)
        self.assertIsNotNone(ucs_node)
        self.assertIsNotNone(astar_node)
        self.assertEqual(ucs_node.path_cost, 418)
        self.assertEqual(astar_node.path_cost, 418)
        self.assertEqual(
            astar_node.solution(),
            ["Arad", "Sibiu", "Rimnicu", "Pitesti", "Bucharest"],
        )

    def test_bfs_dfs_greedy_reach_goal(self) -> None:
        for fn in (
            lambda p: breadth_first_search(p),
            lambda p: depth_first_search(p),
            lambda p: greedy_best_first_search(p, p.h),
        ):
            res = fn(self.problem)
            self.assertIsNotNone(res)
            self.assertEqual(res.solution()[0], "Arad")
            self.assertEqual(res.solution()[-1], "Bucharest")

    def test_connectivity_and_components(self) -> None:
        self.assertTrue(is_connected(self.romania))
        self.assertEqual(len(connected_components(self.romania)), 1)

        disconnected = Graph(dict(Alpha=dict(Beta=1), Gamma=dict(Delta=1)))
        self.assertFalse(is_connected(disconnected))
        self.assertEqual(len(connected_components(disconnected)), 2)

    def test_cycle_detection_and_handshake(self) -> None:
        total_deg = sum(degree(self.romania, v) for v in self.romania.nodes())
        self.assertEqual(total_deg % 2, 0)
        self.assertTrue(has_cycle(self.romania))

        chain = Graph(dict(A=dict(B=1), B=dict(C=1), C=dict(D=1)))
        self.assertFalse(has_cycle(chain))

    def test_eulerian_and_hamiltonian_circuits(self) -> None:
        self.assertFalse(has_eulerian_circuit(self.romania))
        bowtie = Graph(dict(A=dict(B=1, C=1), B=dict(C=1), C=dict(D=1, E=1), D=dict(E=1)))
        self.assertTrue(has_eulerian_circuit(bowtie))
        circuit = find_eulerian_circuit(bowtie)
        self.assertEqual(circuit[0], circuit[-1])
        self.assertEqual(len(circuit) - 1, 6)

        k4 = Graph(dict(A=dict(B=1, C=1, D=1), B=dict(C=1, D=1), C=dict(D=1)))
        star = Graph(dict(Center=dict(L1=1, L2=1, L3=1, L4=1)))
        self.assertTrue(has_hamiltonian_circuit(k4))
        self.assertFalse(has_hamiltonian_circuit(star))


if __name__ == "__main__":
    unittest.main()
