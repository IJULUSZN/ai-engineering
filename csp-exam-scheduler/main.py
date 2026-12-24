"""CLI entry point for the CSP Exam Scheduler."""

from scheduler import ExamSchedulerCSP


def print_timetable(title: str, csp: ExamSchedulerCSP, trace: bool = False) -> None:
    print(f"=== {title} ===")
    result = csp.backtracking_search(trace=trace)
    if result is None:
        print("No valid timetable satisfies all constraints.\n")
        return
    solution, stats = result
    for exam in csp.exams:
        print(f"  {exam:12s} -> {solution[exam]}")
    print(f"  Valid: {csp.validate_solution(solution)} | Stats: {stats}\n")


def main() -> None:
    csp = ExamSchedulerCSP()
    print_timetable("1. Default Exam Timetable (with backtracking trace)", csp, trace=True)

    constrained_csp = ExamSchedulerCSP()
    constrained_csp.domains["Mechanics"] = ["Mon 14:00", "Tue 09:00"]
    print_timetable("2. Domain-Restricted Timetable (Mechanics != Mon 09:00)", constrained_csp, trace=False)


if __name__ == "__main__":
    main()
