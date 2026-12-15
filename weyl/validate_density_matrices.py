
import numpy as np

from weyl.quantum.density_matrices import (
    density_matrix_from_state,
    density_matrix_from_ensemble,
    validate_density_matrix,
    density_matrix_eigenvalues,
    calculate_purity,
    is_pure_density_matrix,
    is_mixed_density_matrix,
)


def check(condition, description):
    if not condition:
        raise AssertionError(f"FAILED: {description}")

    print(f"PASS: {description}")


# Experiment 1: Computational basis state |0>
zero = np.array([1, 0], dtype=complex)
rho_zero = density_matrix_from_state(zero)

check(
    np.allclose(rho_zero, [[1, 0], [0, 0]]),
    "Basis state |0> produces the correct density matrix"
)


# Experiment 2: Computational basis state |1>
one = np.array([0, 1], dtype=complex)
rho_one = density_matrix_from_state(one)

check(
    np.allclose(rho_one, [[0, 0], [0, 1]]),
    "Basis state |1> produces the correct density matrix"
)


# Experiment 3: Coherent superposition |+>
plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
rho_plus = density_matrix_from_state(plus)

expected_plus = np.array([
    [0.5, 0.5],
    [0.5, 0.5]
], dtype=complex)

check(
    np.allclose(rho_plus, expected_plus),
    "Superposition state preserves quantum coherence"
)


# Experiment 4: Complex superposition
complex_state = np.array([1, 1j], dtype=complex) / np.sqrt(2)
rho_complex = density_matrix_from_state(complex_state)

check(
    np.allclose(rho_complex, rho_complex.conj().T),
    "Complex-state density matrix is Hermitian"
)


# Experiment 5: Trace normalization
check(
    np.isclose(np.trace(rho_plus), 1.0),
    "Pure-state density matrix has unit trace"
)


# Experiment 6: Equal classical mixture
rho_mixed = density_matrix_from_ensemble(
    [zero, one],
    [0.5, 0.5]
)

expected_mixed = np.eye(2, dtype=complex) / 2

check(
    np.allclose(rho_mixed, expected_mixed),
    "Equal mixture produces the maximally mixed qubit state"
)


# Experiment 7: Mixed-state trace normalization
check(
    np.isclose(np.trace(rho_mixed), 1.0),
    "Mixed-state density matrix has unit trace"
)


# Experiment 8: Hermiticity
check(
    np.allclose(rho_mixed, rho_mixed.conj().T),
    "Mixed-state density matrix is Hermitian"
)


# Experiment 9: Positive semidefinite eigenvalues
eigenvalues = density_matrix_eigenvalues(rho_mixed)

check(
    np.all(eigenvalues >= -1e-10),
    "Mixed-state eigenvalues are nonnegative"
)


# Experiment 10: Pure-state purity
check(
    np.isclose(calculate_purity(rho_plus), 1.0),
    "Pure quantum state has purity equal to one"
)


# Experiment 11: Maximally mixed-state purity
check(
    np.isclose(calculate_purity(rho_mixed), 0.5),
    "Maximally mixed qubit has purity equal to one half"
)


# Experiment 12: Pure-state classification
check(
    is_pure_density_matrix(rho_plus),
    "Pure-state classification is correct"
)


# Experiment 13: Mixed-state classification
check(
    is_mixed_density_matrix(rho_mixed),
    "Mixed-state classification is correct"
)


# Experiment 14: Physical validity
check(
    validate_density_matrix(rho_plus)
    and validate_density_matrix(rho_mixed),
    "Both pure and mixed density matrices are physically valid"
)


# Experiment 15: Equivalent ensemble representations
rho_same_state = density_matrix_from_ensemble(
    [plus, plus],
    [0.3, 0.7]
)

check(
    np.allclose(rho_same_state, rho_plus),
    "Ensemble of identical states reproduces the same pure state"
)


# Experiment 16: Nonuniform mixture
rho_nonuniform = density_matrix_from_ensemble(
    [zero, one],
    [0.8, 0.2]
)

check(
    np.allclose(
        density_matrix_eigenvalues(rho_nonuniform),
        [0.2, 0.8]
    ),
    "Nonuniform mixture has the expected eigenvalues"
)


# Experiment 17: Invalid negative eigenvalue
invalid_rho = np.array([
    [1.2, 0],
    [0, -0.2]
], dtype=complex)

check(
    not validate_density_matrix(invalid_rho),
    "Non-positive density matrix is rejected"
)


# Experiment 18: Normalization is not silently corrected
try:
    density_matrix_from_state(np.array([1, 1], dtype=complex))
except ValueError:
    rejected = True
else:
    rejected = False

check(
    rejected,
    "Unnormalized pure states are rejected"
)


# Experiment 19: Invalid ensemble probabilities
try:
    density_matrix_from_ensemble(
        [zero, one],
        [0.4, 0.4]
    )
except ValueError:
    rejected = True
else:
    rejected = False

check(
    rejected,
    "Ensemble probabilities that do not sum to one are rejected"
)


# Experiment 20: Larger-dimensional maximally mixed state
rho_four = np.eye(4, dtype=complex) / 4

check(
    validate_density_matrix(rho_four)
    and np.isclose(calculate_purity(rho_four), 0.25),
    "Four-dimensional maximally mixed state has purity one quarter"
)


print("\nAll 20 density-matrix scientific validation experiments passed.")
