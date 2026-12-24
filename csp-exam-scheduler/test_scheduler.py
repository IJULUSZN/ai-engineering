"""Unit tests for the CSP Exam Scheduler."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))

from scheduler import ExamSchedulerCSP


class TestExamSchedulerCSP(unittest.TestCase):
    def test_default_timetable_is_valid(self) -> None:
        csp = ExamSchedulerCSP()
        result = csp.backtracking_search(trace=False)
        self.assertIsNotNone(result)
        solution, stats = result
        self.assertTrue(csp.validate_solution(solution))
        self.assertGreater(stats["attempts"], 0)

    def test_unary_domain_restriction_still_solves(self) -> None:
        csp = ExamSchedulerCSP()
        csp.domains["Mechanics"] = ["Mon 14:00", "Tue 09:00"]
        result = csp.backtracking_search(trace=False)
        self.assertIsNotNone(result)
        solution, _ = result
        self.assertNotEqual(solution["Mechanics"], "Mon 09:00")
        self.assertTrue(csp.validate_solution(solution))

    def test_overconstrained_csp_returns_none(self) -> None:
        csp = ExamSchedulerCSP()
        csp.domains = {exam: ["Mon 09:00"] for exam in csp.exams}
        self.assertIsNone(csp.backtracking_search(trace=False))

    def test_consistency_rejects_conflicting_slot(self) -> None:
        csp = ExamSchedulerCSP()
        partial = {"Calculus": "Mon 09:00"}
        self.assertFalse(csp.is_consistent("Circuits", "Mon 09:00", partial))
        self.assertTrue(csp.is_consistent("Circuits", "Mon 14:00", partial))


if __name__ == "__main__":
    unittest.main()
