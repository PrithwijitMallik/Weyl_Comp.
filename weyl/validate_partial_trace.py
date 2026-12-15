
import numpy as np

from weyl.quantum.partial_trace import (
    partial_trace,
    partial_trace_all_but,
    reduced_density_matrix,
)


def check(condition, description):
    if not condition:
        raise AssertionError(f"FAILED: {description}")

    print(f"PASS: {description}")


print("\nPARTIAL TRACE SCIENTIFIC VALIDATION\n")

# Experiment 1: Bell-state reduction
bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
rho = np.outer(bell, bell.conj())

reduced = reduced_density_matrix(rho, (2, 2), 0)

check(
    np.allclose(reduced, np.eye(2) / 2),
    "Bell state reduces to maximally mixed state",
)

# Experiment 2: Both Bell subsystems
reduced_b = reduced_density_matrix(rho, (2, 2), 1)

check(
    np.allclose(reduced, reduced_b),
    "Both Bell subsystems have identical reduced states",
)

# Experiment 3: Product-state reduction
a = np.array([1, 0], dtype=complex)
b = np.array([0, 1], dtype=complex)

product = np.kron(a, b)
product_rho = np.outer(product, product.conj())

reduced_product = reduced_density_matrix(
    product_rho,
    (2, 2),
    0,
)

check(
    np.allclose(reduced_product, np.outer(a, a.conj())),
    "Product state preserves subsystem state",
)

# Experiment 4: Trace preservation
check(
    np.isclose(np.trace(reduced), 1.0),
    "Reduced density matrix has unit trace",
)

# Experiment 5: Hermiticity
check(
    np.allclose(reduced, reduced.conj().T),
    "Reduced density matrix is Hermitian",
)

# Experiment 6: Positivity
check(
    np.all(np.linalg.eigvalsh(reduced) >= -1e-10),
    "Reduced density matrix is positive semidefinite",
)

# Experiment 7: Three-qubit GHZ state
ghz = np.zeros(8, dtype=complex)
ghz[0] = 1 / np.sqrt(2)
ghz[7] = 1 / np.sqrt(2)

ghz_rho = np.outer(ghz, ghz.conj())

ghz_reduced = reduced_density_matrix(
    ghz_rho,
    (2, 2, 2),
    0,
)

check(
    np.allclose(ghz_reduced, np.eye(2) / 2),
    "GHZ subsystem is maximally mixed",
)

# Experiment 8: Non-adjacent subsystem tracing
dimensions = (2, 3, 2)

state = np.zeros(12, dtype=complex)
state[0] = 1

rho_mixed_dimensions = np.outer(state, state.conj())

reduced_middle = partial_trace(
    rho_mixed_dimensions,
    dimensions,
    trace_out=(0, 2),
)

expected = np.zeros((3, 3), dtype=complex)
expected[0, 0] = 1

check(
    np.allclose(reduced_middle, expected),
    "Non-adjacent subsystem tracing works",
)

# Experiment 9: Partial trace over multiple subsystems
reduced_multiple = partial_trace(
    ghz_rho,
    (2, 2, 2),
    trace_out=(1, 2),
)

check(
    np.allclose(reduced_multiple, np.eye(2) / 2),
    "Multiple subsystem tracing works",
)

# Experiment 10: Retain selected subsystems
reduced_keep = partial_trace_all_but(
    ghz_rho,
    (2, 2, 2),
    keep=(0,),
)

check(
    np.allclose(reduced_keep, ghz_reduced),
    "Keep-subsystem operation agrees with partial trace",
)

# Experiment 11: Mixed-state reduction
mixed = np.diag([0.1, 0.2, 0.3, 0.4]).astype(complex)

mixed_reduced = reduced_density_matrix(
    mixed,
    (2, 2),
    0,
)

check(
    np.allclose(
        mixed_reduced,
        np.diag([0.3, 0.7]),
    ),
    "Mixed-state reduction is correct",
)

# Experiment 12: Complex coherence handling
coherent_state = np.array(
    [1, 1j, 0, 0],
    dtype=complex,
) / np.sqrt(2)

coherent_rho = np.outer(
    coherent_state,
    coherent_state.conj(),
)

coherent_reduced = reduced_density_matrix(
    coherent_rho,
    (2, 2),
    0,
)

check(
    np.allclose(
        coherent_reduced,
        np.diag([1, 0]),
    ),
    "Complex product-state reduction is correct",
)

print("\nAll 12 scientific validation experiments passed.")
