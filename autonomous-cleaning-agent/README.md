# Autonomous Cleaning Agent

A Python simulation suite modeling intelligent vacuum-cleaning agents operating in a discrete 1D hallway environment under deterministic, resource-constrained, and stochastic (noisy-sensor) conditions.

## Features

- **Simple Reflex Agent (`robot_brain`)**: Maps perceived room state (`1` = Dirty, `0` = Clean) directly to actions (`CLEAN`, `MOVE_RIGHT`).
- **Resource-Constrained Agent (`run_battery_simulation`)**: Models energy budgets where `CLEAN` and `MOVE_RIGHT` actions consume different battery units and halts safely when power is insufficient.
- **Noisy Sensor & Fault-Tolerant Policy (`sense_environment`, `robust_robot_brain`)**: Simulates a 20% sensor failure rate returning `'UNKNOWN'` and resolves ambiguity via a `RESCAN` policy instead of skipping dirty rooms or wasting actions.
- **Sensor Diagnostics (`run_sensor_diagnostics`)**: Monte Carlo verification over 10,000 trials confirming the empirical sensor failure rate.

## Usage

```bash
python main.py
```

## Running Tests

```bash
python -m unittest test_agent.py -v
```
