"""Constraint Satisfaction Problem (CSP) Exam Scheduler using Backtracking Search."""

from typing import Dict, List, Optional, Set, Tuple

DEFAULT_EXAMS: List[str] = ["Calculus", "Circuits", "Programming", "Mechanics"]
DEFAULT_SLOTS: List[str] = ["Mon 09:00", "Mon 14:00", "Tue 09:00"]
DEFAULT_CONFLICTS: Dict[str, Set[str]] = {
    "Calculus": {"Circuits", "Programming"},
    "Circuits": {"Calculus", "Mechanics"},
    "Programming": {"Calculus", "Mechanics"},
    "Mechanics": {"Circuits", "Programming"},
}


class ExamSchedulerCSP:
    """Models an exam timetabling problem as a binary Constraint Satisfaction Problem."""

    def __init__(
        self,
        exams: Optional[List[str]] = None,
        domains: Optional[Dict[str, List[str]]] = None,
        conflicts: Optional[Dict[str, Set[str]]] = None,
    ):
        self.exams = list(exams) if exams is not None else list(DEFAULT_EXAMS)
        if domains is not None:
            self.domains = {exam: list(slots) for exam, slots in domains.items()}
        else:
            self.domains = {exam: list(DEFAULT_SLOTS) for exam in self.exams}
        self.conflicts = (
            {k: set(v) for k, v in conflicts.items()}
            if conflicts is not None
            else {k: set(v) for k, v in DEFAULT_CONFLICTS.items()}
        )

    def is_consistent(
        self,
        exam: str,
        slot: str,
        assignment: Dict[str, str],
        trace: bool = False,
    ) -> bool:
        """Return True when assigning `exam = slot` violates no conflict constraints."""
        for other_exam in self.conflicts.get(exam, set()):
            if assignment.get(other_exam) == slot:
                if trace:
                    print(f"Reject {exam} = {slot}: conflicts with {other_exam}")
                return False
        return True

    def backtracking_search(
        self,
        assignment: Optional[Dict[str, str]] = None,
        depth: int = 0,
        trace: bool = False,
        stats: Optional[Dict[str, int]] = None,
    ) -> Optional[Tuple[Dict[str, str], Dict[str, int]]]:
        """Return `(solution, stats)` if a valid timetable exists, else `None`."""
        if assignment is None:
            assignment = {}
        if stats is None:
            stats = {"attempts": 0, "backtracks": 0}

        if len(assignment) == len(self.exams):
            return assignment.copy(), stats

        exam = next(e for e in self.exams if e not in assignment)

        for slot in self.domains[exam]:
            stats["attempts"] += 1
            if trace:
                print("  " * depth + f"Try {exam} = {slot}")

            if self.is_consistent(exam, slot, assignment):
                assignment[exam] = slot
                result = self.backtracking_search(assignment, depth + 1, trace, stats)
                if result is not None:
                    return result
                del assignment[exam]

        stats["backtracks"] += 1
        if trace:
            print("  " * depth + f"Backtrack from {exam}")
        return None

    def validate_solution(self, solution: Optional[Dict[str, str]]) -> bool:
        """Verify completeness, legal domain values, and all binary conflict constraints."""
        if solution is None or set(solution) != set(self.exams):
            return False
        if any(solution[e] not in self.domains[e] for e in self.exams):
            return False
        for exam in self.exams:
            for other_exam in self.conflicts.get(exam, set()):
                if solution[exam] == solution[other_exam]:
                    return False
        return True
