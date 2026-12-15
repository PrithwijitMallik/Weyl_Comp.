
import numpy as np

from weyl.quantum.observables import (
    validate_observable,
    observable_eigensystem,
    measurement_probabilities,
    post_measurement_state,
    measure_observable,
)

from weyl.quantum.density_matrices import (
    validate_density_matrix,
)


passed = 0


def check(description, condition):
    global passed

    if not condition:
        raise AssertionError(f"FAILED: {description}")

    passed += 1
    print(f"PASS: {description}")


# --------------------------------------------------
# 1. Define observables and quantum states
# --------------------------------------------------

X = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

Y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=complex)

Z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)

I = np.eye(2, dtype=complex)

zero = np.array([1, 0], dtype=complex)
one = np.array([0, 1], dtype=complex)

plus = np.array([1, 1], dtype=complex) / np.sqrt(2)

# --------------------------------------------------
# 2. Observable validation
# --------------------------------------------------

check(
    "Pauli X is Hermitian",
    validate_observable(X)
)

check(
    "Pauli Y is Hermitian",
    validate_observable(Y)
)

check(
    "Pauli Z is Hermitian",
    validate_observable(Z)
)

check(
    "Identity is a valid observable",
    validate_observable(I)
)

# --------------------------------------------------
# 3. Eigenvalues and projectors
# --------------------------------------------------

z_values, z_projectors = observable_eigensystem(Z)

check(
    "Pauli Z eigenvalues are -1 and +1",
    np.allclose(z_values, [-1, 1])
)

check(
    "Pauli Z has two eigenspace projectors",
    len(z_projectors) == 2
)

check(
    "Pauli Z projectors sum to identity",
    np.allclose(sum(z_projectors), I)
)

# --------------------------------------------------
# 4. Measurement probabilities
# --------------------------------------------------

p_zero_z = measurement_probabilities(zero, Z)

check(
    "|0> measured in Z basis gives +1 with certainty",
    np.allclose(p_zero_z, [0, 1])
)

p_one_z = measurement_probabilities(one, Z)

check(
    "|1> measured in Z basis gives -1 with certainty",
    np.allclose(p_one_z, [1, 0])
)

p_zero_x = measurement_probabilities(zero, X)

check(
    "|0> measured in X basis gives equal probabilities",
    np.allclose(p_zero_x, [0.5, 0.5])
)

p_plus_x = measurement_probabilities(plus, X)

check(
    "|+> measured in X basis gives +1 with certainty",
    np.allclose(p_plus_x, [0, 1])
)

# --------------------------------------------------
# 5. Post-measurement pure states
# --------------------------------------------------

collapsed = post_measurement_state(zero, X, 1)

expected_plus = plus

check(
    "X measurement transforms |0> into |+> for outcome +1",
    np.allclose(collapsed, expected_plus)
)

collapsed_zero = post_measurement_state(plus, Z, 1)

check(
    "Z measurement outcome +1 produces |0>",
    np.allclose(collapsed_zero, zero)
)

# --------------------------------------------------
# 6. Density-matrix measurements
# --------------------------------------------------

rho = np.diag([0.25, 0.75]).astype(complex)

check(
    "Mixed input density matrix is physically valid",
    validate_density_matrix(rho)
)

mixed_probabilities = measurement_probabilities(rho, Z)

check(
    "Mixed-state Z probabilities are 0.75 and 0.25",
    np.allclose(mixed_probabilities, [0.75, 0.25])
)

collapsed_rho = post_measurement_state(rho, Z, -1)

expected_rho = np.array([
    [0, 0],
    [0, 1]
], dtype=complex)

check(
    "Mixed-state measurement produces the correct conditional state",
    np.allclose(collapsed_rho, expected_rho)
)

check(
    "Post-measurement density matrix remains valid",
    validate_density_matrix(collapsed_rho)
)

# --------------------------------------------------
# 7. Degenerate observable and coherence
# --------------------------------------------------

degenerate_observable = np.diag([1, 1, 2]).astype(complex)

degenerate_state = (
    np.array([1, 1, 1], dtype=complex) / np.sqrt(3)
)

values, projectors = observable_eigensystem(
    degenerate_observable
)

check(
    "Degenerate eigenvalue is grouped into one outcome",
    np.allclose(values, [1, 2])
)

check(
    "Degenerate observable has two eigenspace projectors",
    len(projectors) == 2
)

degenerate_result = post_measurement_state(
    degenerate_state,
    degenerate_observable,
    1
)

expected_degenerate = (
    np.array([1, 1, 0], dtype=complex) / np.sqrt(2)
)

check(
    "Luders update preserves coherence in degenerate subspace",
    np.allclose(degenerate_result, expected_degenerate)
)

# --------------------------------------------------
# 8. Statistical sampling experiment
# --------------------------------------------------

shots = 20000

samples = measure_observable(
    zero,
    X,
    shots=shots,
    rng=np.random.default_rng(42)
)

frequency_minus = np.count_nonzero(samples == -1) / shots
frequency_plus = np.count_nonzero(samples == 1) / shots

check(
    "Sampling produces the expected -1 frequency",
    abs(frequency_minus - 0.5) < 0.02
)

check(
    "Sampling produces the expected +1 frequency",
    abs(frequency_plus - 0.5) < 0.02
)

# --------------------------------------------------
# 9. Final report
# --------------------------------------------------

print()
print("=" * 55)
print(f"All {passed} observable scientific validation experiments passed.")
print("=" * 55)
