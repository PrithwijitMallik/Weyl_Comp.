
import numpy as np

from weyl.quantum.computing.state_preparation import (
    build_state_preparation_unitary,
    simulate_state_preparation,
    sample_prepared_state,
)


def check(name, condition):
    if not condition:
        raise AssertionError(f"FAILED: {name}")
    print(f"PASSED: {name}")


print("\nQUANTUM STATE PREPARATION — MANUAL VALIDATION\n")

# Experiment 1: Computational basis state |11>
target = np.array([0, 0, 0, 1], dtype=complex)
result = simulate_state_preparation(target)

check(
    "Basis state preparation",
    np.allclose(result["prepared_state"], target)
)

# Experiment 2: Bell state
bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
result = simulate_state_preparation(bell)

check(
    "Bell state preparation",
    np.allclose(result["prepared_state"], bell)
)

check(
    "Bell state fidelity",
    np.isclose(result["fidelity"], 1.0, atol=1e-10)
)

# Experiment 3: Three-qubit GHZ state
ghz = np.zeros(8, dtype=complex)
ghz[0] = 1 / np.sqrt(2)
ghz[7] = 1 / np.sqrt(2)

result = simulate_state_preparation(ghz)

check(
    "Three-qubit GHZ preparation",
    np.allclose(result["prepared_state"], ghz)
)

# Experiment 4: Random normalized states
rng = np.random.default_rng(42)

for number_of_qubits in range(1, 6):
    dimension = 2 ** number_of_qubits

    random_state = (
        rng.normal(size=dimension)
        + 1j * rng.normal(size=dimension)
    )

    random_state /= np.linalg.norm(random_state)

    result = simulate_state_preparation(random_state)

    check(
        f"Random {number_of_qubits}-qubit state",
        np.allclose(
            result["prepared_state"],
            random_state,
            atol=1e-10
        )
    )

# Experiment 5: Unitary properties
target = np.array([1, 1j, -1, -1j], dtype=complex) / 2

unitary = build_state_preparation_unitary(target)

identity = np.eye(4, dtype=complex)

check(
    "Unitary normalization",
    np.allclose(unitary.conj().T @ unitary, identity, atol=1e-10)
)

check(
    "Unitary first column",
    np.allclose(unitary[:, 0], target, atol=1e-10)
)

# Experiment 6: Measurement probabilities
target = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)

result = sample_prepared_state(
    target,
    shots=10000,
    seed=42
)

counts = result["counts"]

check(
    "Measurement count total",
    sum(counts.values()) == 10000
)

observed_zero = counts.get(0, 0) / 10000
observed_three = counts.get(3, 0) / 10000

check(
    "Bell measurement distribution",
    abs(observed_zero - 0.5) < 0.03
    and abs(observed_three - 0.5) < 0.03
)

# Experiment 7: Reproducibility
first = sample_prepared_state(target, shots=1000, seed=123)
second = sample_prepared_state(target, shots=1000, seed=123)

check(
    "Reproducible sampling",
    first["counts"] == second["counts"]
)

print("\nALL MANUAL VALIDATION EXPERIMENTS PASSED.")
