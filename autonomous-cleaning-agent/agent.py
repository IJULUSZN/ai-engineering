"""Autonomous Cleaning Agent simulations across deterministic, resource-constrained, and noisy environments."""

from dataclasses import dataclass
import random
from typing import Callable, Dict, List, Optional, Tuple, Union

SensorReading = Union[int, str]


def robot_brain(room_status: int) -> str:
    """Simple reflex agent policy for a deterministic hallway environment."""
    if room_status == 1:
        return "CLEAN"
    if room_status == 0:
        return "MOVE_RIGHT"
    raise ValueError(f"Unexpected room status: {room_status!r}")


def sense_environment(
    actual_room_status: int,
    failure_rate: float = 0.20,
    rng: Optional[random.Random] = None,
) -> SensorReading:
    """Simulate a noisy sensor that returns 'UNKNOWN' with probability `failure_rate`."""
    generator = rng if rng is not None else random
    if generator.random() < failure_rate:
        return "UNKNOWN"
    return actual_room_status


def robust_robot_brain(sensor_reading: SensorReading) -> str:
    """Fault-tolerant reflex policy that handles 'UNKNOWN' sensor readings.

    When the sensor fails ('UNKNOWN'), the agent chooses 'RESCAN' rather than
    blindly moving past a potentially dirty room or wasting power cleaning a clean one.
    """
    if sensor_reading == 1:
        return "CLEAN"
    if sensor_reading == 0:
        return "MOVE_RIGHT"
    if sensor_reading == "UNKNOWN":
        return "RESCAN"
    raise ValueError(f"Unexpected sensor reading: {sensor_reading!r}")


@dataclass
class SimulationResult:
    """Summary of an autonomous cleaning simulation run."""

    final_hallway: List[int]
    final_position: int
    steps: int
    remaining_battery: Optional[int] = None
    rescans: int = 0
    cleaned_all: bool = False


def run_reflex_simulation(
    hallway: List[int],
    verbose: bool = False,
) -> SimulationResult:
    """Run a deterministic simple-reflex cleaning simulation."""
    env = list(hallway)
    position = 0
    steps = 0

    while position < len(env):
        steps += 1
        status = env[position]
        action = robot_brain(status)
        if verbose:
            print(f"Step {steps}: pos={position}, status={status}, action={action}")
        if action == "CLEAN":
            env[position] = 0
        elif action == "MOVE_RIGHT":
            position += 1

    return SimulationResult(
        final_hallway=env,
        final_position=position,
        steps=steps,
        cleaned_all=(sum(env) == 0),
    )


def run_battery_simulation(
    hallway: List[int],
    initial_battery: int = 10,
    clean_cost: int = 2,
    move_cost: int = 1,
    verbose: bool = False,
) -> SimulationResult:
    """Run a resource-constrained simulation where each action consumes battery."""
    env = list(hallway)
    position = 0
    battery = initial_battery
    steps = 0

    while position < len(env) and battery > 0:
        status = env[position]
        action = robot_brain(status)
        cost = clean_cost if action == "CLEAN" else move_cost
        if battery < cost:
            if verbose:
                print(f"Battery too low ({battery}) for action {action} (cost={cost}). Stopping.")
            break

        steps += 1
        battery -= cost
        if action == "CLEAN":
            env[position] = 0
        elif action == "MOVE_RIGHT":
            position += 1

        if verbose:
            print(f"Step {steps}: pos={position}, action={action}, battery={battery}, env={env}")

    return SimulationResult(
        final_hallway=env,
        final_position=position,
        steps=steps,
        remaining_battery=battery,
        cleaned_all=(sum(env) == 0),
    )


def run_noisy_simulation(
    hallway: List[int],
    failure_rate: float = 0.20,
    max_steps: int = 100,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> SimulationResult:
    """Run a stochastic simulation with a faulty sensor and robust policy."""
    env = list(hallway)
    rng = random.Random(seed)
    position = 0
    steps = 0
    rescans = 0

    while position < len(env) and steps < max_steps:
        steps += 1
        reading = sense_environment(env[position], failure_rate=failure_rate, rng=rng)
        action = robust_robot_brain(reading)

        if verbose:
            print(f"Step {steps}: pos={position}, reading={reading!r}, action={action}")

        if action == "CLEAN":
            env[position] = 0
        elif action == "MOVE_RIGHT":
            position += 1
        elif action == "RESCAN":
            rescans += 1

    return SimulationResult(
        final_hallway=env,
        final_position=position,
        steps=steps,
        rescans=rescans,
        cleaned_all=(sum(env) == 0),
    )


def run_sensor_diagnostics(
    trials: int = 10000,
    failure_rate: float = 0.20,
    seed: Optional[int] = 42,
    sensor_fn: Callable[..., SensorReading] = sense_environment,
) -> Dict[str, float]:
    """Measure the empirical failure rate of the noisy sensor over `trials` samples."""
    rng = random.Random(seed)
    unknown_count = sum(
        1 for _ in range(trials) if sensor_fn(1, failure_rate=failure_rate, rng=rng) == "UNKNOWN"
    )
    return {
        "trials": float(trials),
        "unknown_count": float(unknown_count),
        "error_rate_pct": (unknown_count / trials) * 100.0,
    }
