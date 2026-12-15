
import numpy as np

from weyl.quantum.computing.hamiltonian_simulation import (
    build_time_evolution_operator,
    simulate_hamiltonian_evolution,
    simulate_hamiltonian_evolution_steps,
    calculate_energy_expectation,
    calculate_energy_variance,
)


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"PASS: {message}")


# Experiment 1: Unitary evolution
H = np.array([
    [0, 1],
    [1, 0],
], dtype=complex)

time = 0.73
U = build_time_evolution_operator(H, time)

identity = np.eye(2, dtype=complex)

check(
    np.allclose(U.conj().T @ U, identity, atol=1e-10),
    "Time-evolution operator is unitary",
)


# Experiment 2: State normalization
initial_state = np.array([1, 0], dtype=complex)

result = simulate_hamiltonian_evolution(
    H,
    initial_state,
    time,
)

check(
    np.isclose(np.linalg.norm(result["state"]), 1.0),
    "State normalization is preserved",
)


# Experiment 3: Analytical solution for Pauli-X Hamiltonian
# exp(-i X t)|0> = cos(t)|0> - i sin(t)|1>

expected_state = np.array([
    np.cos(time),
    -1j * np.sin(time),
])

check(
    np.allclose(result["state"], expected_state, atol=1e-10),
    "Evolution agrees with analytical Pauli-X solution",
)


# Experiment 4: Reversibility
forward = simulate_hamiltonian_evolution(
    H,
    initial_state,
    time,
)

backward = simulate_hamiltonian_evolution(
    H,
    forward["state"],
    -time,
)

check(
    np.allclose(backward["state"], initial_state, atol=1e-10),
    "Forward and backward evolution are reversible",
)


# Experiment 5: Energy conservation
initial_energy = calculate_energy_expectation(
    H,
    initial_state,
)

final_energy = calculate_energy_expectation(
    H,
    result["state"],
)

check(
    np.isclose(initial_energy, final_energy, atol=1e-10),
    "Energy expectation is conserved",
)


# Experiment 6: Energy variance conservation
initial_variance = calculate_energy_variance(
    H,
    initial_state,
)

final_variance = calculate_energy_variance(
    H,
    result["state"],
)

check(
    np.isclose(initial_variance, final_variance, atol=1e-10),
    "Energy variance is conserved",
)


# Experiment 7: Multiple time points
times = np.linspace(0, 2 * np.pi, 101)

steps = simulate_hamiltonian_evolution_steps(
    H,
    initial_state,
    times,
)

check(
    steps["states"].shape == (101, 2),
    "Multiple-time evolution returns the expected state dimensions",
)

check(
    np.allclose(
        np.linalg.norm(steps["states"], axis=1),
        1.0,
        atol=1e-10,
    ),
    "All states in the time series remain normalized",
)


# Experiment 8: Full-period recurrence
check(
    np.allclose(
        steps["states"][-1],
        initial_state,
        atol=1e-10,
    ),
    "Pauli-X evolution returns to its initial state after 2π",
)


# Experiment 9: Zero-time evolution
zero_time = simulate_hamiltonian_evolution(
    H,
    initial_state,
    0.0,
)

check(
    np.allclose(zero_time["state"], initial_state, atol=1e-10),
    "Zero-time evolution leaves the state unchanged",
)


# Experiment 10: Different Hermitian Hamiltonian
H2 = np.array([
    [1, 0],
    [0, 3],
], dtype=complex)

state2 = np.array([
    1 / np.sqrt(2),
    1 / np.sqrt(2),
], dtype=complex)

result2 = simulate_hamiltonian_evolution(
    H2,
    state2,
    np.pi / 2,
)

check(
    np.isclose(result2["energy_expectation"], 2.0, atol=1e-10),
    "Diagonal Hamiltonian preserves the expected energy",
)

check(
    np.isclose(result2["energy_variance"], 1.0, atol=1e-10),
    "Diagonal Hamiltonian gives the analytical energy variance",
)


print("\nAll 12 Hamiltonian Simulation validation checks passed.")
