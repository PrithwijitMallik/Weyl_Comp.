
import numpy as np

from weyl.quantum.computing.quantum_counting import (
    simulate_quantum_counting,
    sample_quantum_counting,
)


def validate_case(name, search_qubits, marked_states, counting_qubits):
    result = simulate_quantum_counting(
        search_qubits,
        marked_states,
        counting_qubits
    )

    actual = len(marked_states)
    estimated = result["estimated_marked_states"]

    print(f"\n{name}")
    print("-" * 45)
    print(f"Search states:       {2 ** search_qubits}")
    print(f"Actual marked:       {actual}")
    print(f"Estimated marked:    {estimated:.8f}")
    print(f"Most likely estimate:{result['most_likely_estimate']:.8f}")
    print(f"Probability sum:     {np.sum(result['probabilities']):.12f}")
    print(f"State norm:          {np.linalg.norm(result['state']):.12f}")

    assert np.isclose(np.sum(result["probabilities"]), 1.0)
    assert np.isclose(np.linalg.norm(result["state"]), 1.0)

    return abs(estimated - actual)


print("=" * 55)
print("WEYL COMPUTATION - QUANTUM COUNTING VALIDATION")
print("=" * 55)

# Experiment 1: No marked states.
validate_case(
    "Experiment 1: Zero marked states",
    2,
    [],
    4
)

# Experiment 2: Every state is marked.
validate_case(
    "Experiment 2: All states marked",
    2,
    [0, 1, 2, 3],
    4
)

# Experiment 3: One marked state.
validate_case(
    "Experiment 3: One marked state",
    2,
    [1],
    7
)

# Experiment 4: Two marked states.
validate_case(
    "Experiment 4: Two marked states",
    3,
    [1, 5],
    7
)

# Experiment 5: Resolution convergence.
print("\nExperiment 5: Phase-estimation resolution")
print("-" * 45)

low_error = validate_case(
    "Three counting qubits",
    2,
    [1],
    3
)

high_error = validate_case(
    "Seven counting qubits",
    2,
    [1],
    7
)

print(f"\nLow-resolution error:  {low_error:.8f}")
print(f"High-resolution error: {high_error:.8f}")

assert high_error <= low_error + 1e-10

# Experiment 6: Sampling reproducibility and shot count.
print("\nExperiment 6: Measurement sampling")
print("-" * 45)

sample = sample_quantum_counting(
    3,
    [1, 5],
    5,
    shots=10000,
    seed=42
)

print(f"Shots:                 {sample['shots']}")
print(f"Measurement outcomes:  {sum(sample['measurement_counts'].values())}")
print(f"Sample mean estimate:  {sample['sample_mean']:.8f}")
print(f"Sample standard dev.:  {sample['sample_std']:.8f}")
print(f"Outcome counts:        {sample['measurement_counts']}")

assert sum(sample["measurement_counts"].values()) == 10000

print("\n" + "=" * 55)
print("ALL MANUAL VALIDATION CHECKS PASSED")
print("=" * 55)
