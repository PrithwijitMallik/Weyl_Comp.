
import numpy as np

from weyl.quantum.computing.qft import (
    build_qft_circuit,
    build_approximate_qft_circuit,
)
from weyl.quantum.computing.simulator import simulate_circuit


# Experiment configuration
NUMBER_OF_QUBITS = 5
NUMBER_OF_STATES = 100
RANDOM_SEED = 42

dimension = 2 ** NUMBER_OF_QUBITS

rng = np.random.default_rng(RANDOM_SEED)

# Construct exact QFT circuit
exact_circuit = build_qft_circuit(NUMBER_OF_QUBITS)

# Generate reproducible random normalized states
states = []

for _ in range(NUMBER_OF_STATES):
    state = (
        rng.normal(size=dimension)
        + 1j * rng.normal(size=dimension)
    )

    state = state / np.linalg.norm(state)
    states.append(state)


print("\nAPPROXIMATE QUANTUM FOURIER TRANSFORM EXPERIMENT")
print("=" * 65)
print(f"Number of qubits: {NUMBER_OF_QUBITS}")
print(f"Random input states: {NUMBER_OF_STATES}")
print(f"Random seed: {RANDOM_SEED}")
print(f"Exact QFT operations: {len(exact_circuit.operations)}")

print("\nRESULTS")
print("-" * 65)

for degree in range(1, NUMBER_OF_QUBITS):

    approximate_circuit = build_approximate_qft_circuit(
        NUMBER_OF_QUBITS,
        approximation_degree=degree,
    )

    fidelities = []

    for state in states:

        exact_output = simulate_circuit(
            exact_circuit,
            state,
        )

        approximate_output = simulate_circuit(
            approximate_circuit,
            state,
        )

        fidelity = abs(
            np.vdot(exact_output, approximate_output)
        ) ** 2

        fidelities.append(float(fidelity))

    average_fidelity = np.mean(fidelities)
    minimum_fidelity = np.min(fidelities)

    approximate_operations = len(approximate_circuit.operations)

    operation_reduction = (
        1 - approximate_operations / len(exact_circuit.operations)
    ) * 100

    print(f"\nApproximation degree: {degree}")
    print(f"Operations: {approximate_operations}")
    print(f"Average fidelity: {average_fidelity:.10f}")
    print(f"Minimum observed fidelity: {minimum_fidelity:.10f}")
    print(f"Operation reduction: {operation_reduction:.2f}%")

print("\nExperiment completed.")
