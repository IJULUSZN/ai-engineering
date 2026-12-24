"""CLI entry point for the Autonomous Cleaning Agent simulations."""

from agent import (
    run_battery_simulation,
    run_noisy_simulation,
    run_reflex_simulation,
    run_sensor_diagnostics,
)


def main() -> None:
    hallway = [1, 0, 1, 1, 0]
    print(f"Initial hallway (1=Dirty, 0=Clean): {hallway}\n")

    print("=== 1. Deterministic Simple Reflex Agent ===")
    reflex_res = run_reflex_simulation(hallway, verbose=True)
    print(f"Result: {reflex_res}\n")

    print("=== 2. Resource-Constrained (Battery-Aware) Agent ===")
    battery_res = run_battery_simulation(hallway, initial_battery=10, verbose=True)
    print(f"Result: {battery_res}\n")

    print("=== 3. Stochastic Noisy-Sensor Agent ===")
    noisy_res = run_noisy_simulation(hallway, failure_rate=0.20, seed=42, verbose=True)
    print(f"Result: {noisy_res}\n")

    print("=== 4. Sensor Diagnostics (10,000 trials) ===")
    diag = run_sensor_diagnostics(trials=10000, failure_rate=0.20, seed=42)
    print(
        f"Tested {int(diag['trials'])} times -> "
        f"'UNKNOWN' rate: {diag['error_rate_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
