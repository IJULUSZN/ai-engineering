# CSP Exam Scheduler

A Constraint Satisfaction Problem (CSP) solver for university exam timetabling using recursive backtracking search, conflict-graph consistency checking, and solution validation.

## Features

- **CSP Formulation (`ExamSchedulerCSP`)**: Models exam variables, mutable per-exam time-slot domains, and symmetric binary conflict constraints.
- **Consistency Checking (`is_consistent`)**: Verifies partial assignments against conflict neighbors before branching.
- **Backtracking Search (`backtracking_search`)**: Explores the search tree recursively, tracks `attempts` and `backtracks`, and supports optional execution tracing.
- **Solution Verification (`validate_solution`)**: Validates completeness, domain legality, and conflict satisfaction.

## Usage

```bash
python main.py
```

## Running Tests

```bash
python -m unittest test_scheduler.py -v
```
