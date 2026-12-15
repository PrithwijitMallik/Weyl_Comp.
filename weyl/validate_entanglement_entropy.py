
"""Manual scientific validation of Weyl entanglement entropy."""

import numpy as np

from weyl.quantum.entanglement_entropy import (
    von_neumann_entropy,
    reduced_state_entropy,
    bipartite_entanglement_entropy,
    reduced_state_purity,
    linear_entropy,
    is_entangled_pure_state,
)


def density_matrix(state):
    return np.outer(state, state.conj())


def check(description, condition):
    if not condition:
        raise AssertionError(f"FAILED: {description}")

    print(f"PASS: {description}")


def main():
    experiments = 0

    # Experiment 1: Pure state entropy must be zero.
    rho = density_matrix(np.array([1, 0], dtype=complex))
    check("Pure-state entropy is zero",
          np.isclose(von_neumann_entropy(rho), 0.0))
    experiments += 1

    # Experiment 2: Maximally mixed qubit has one bit of entropy.
    rho = np.eye(2, dtype=complex) / 2
    check("Maximally mixed qubit entropy is one bit",
          np.isclose(von_neumann_entropy(rho), 1.0))
    experiments += 1

    # Experiment 3: Maximally mixed four-level state has two bits.
    rho = np.eye(4, dtype=complex) / 4
    check("Four-level maximally mixed entropy is two bits",
          np.isclose(von_neumann_entropy(rho), 2.0))
    experiments += 1

    # Experiment 4: Bell state has one bit of entanglement entropy.
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    rho_bell = density_matrix(bell)
    entropy = bipartite_entanglement_entropy(rho_bell, [2, 2])

    check("Bell state entanglement entropy is one bit",
          np.isclose(entropy, 1.0))
    experiments += 1

    # Experiment 5: Both Bell subsystems have equal entropy.
    entropy_a = bipartite_entanglement_entropy(
        rho_bell, [2, 2], subsystem=0
    )
    entropy_b = bipartite_entanglement_entropy(
        rho_bell, [2, 2], subsystem=1
    )

    check("Bell-state subsystem entropies are equal",
          np.isclose(entropy_a, entropy_b))
    experiments += 1

    # Experiment 6: Bell-state reduced density matrix has purity 1/2.
    purity = reduced_state_purity(rho_bell, [2, 2], [0])

    check("Bell-state reduced purity is one half",
          np.isclose(purity, 0.5))
    experiments += 1

    # Experiment 7: Product state has zero entanglement entropy.
    product = np.array([0, 1, 0, 0], dtype=complex)
    rho_product = density_matrix(product)

    entropy = bipartite_entanglement_entropy(rho_product, [2, 2])

    check("Product-state entanglement entropy is zero",
          np.isclose(entropy, 0.0))
    experiments += 1

    # Experiment 8: Product state is not entangled.
    check("Product state is correctly identified as separable",
          not is_entangled_pure_state(rho_product, [2, 2]))
    experiments += 1

    # Experiment 9: Bell state is correctly identified as entangled.
    check("Bell state is correctly identified as entangled",
          is_entangled_pure_state(rho_bell, [2, 2]))
    experiments += 1

    # Experiment 10: A Bell state with a relative complex phase
    # must retain one bit of entanglement.
    phased_bell = np.array([1, 0, 0, 1j], dtype=complex) / np.sqrt(2)
    rho_phased = density_matrix(phased_bell)

    entropy = bipartite_entanglement_entropy(rho_phased, [2, 2])

    check("Complex-phase Bell state has one bit of entropy",
          np.isclose(entropy, 1.0))
    experiments += 1

    # Experiment 11: Linear entropy of a maximally mixed qubit is 1/2.
    rho = np.eye(2, dtype=complex) / 2

    check("Maximally mixed qubit linear entropy is one half",
          np.isclose(linear_entropy(rho), 0.5))
    experiments += 1

    # Experiment 12: A three-qubit GHZ state has one bit of
    # entropy in each single-qubit reduced state.
    ghz = np.zeros(8, dtype=complex)
    ghz[0] = 1 / np.sqrt(2)
    ghz[7] = 1 / np.sqrt(2)
    rho_ghz = density_matrix(ghz)

    entropy = reduced_state_entropy(rho_ghz, [2, 2, 2], [0])

    check("GHZ single-qubit reduced entropy is one bit",
          np.isclose(entropy, 1.0))
    experiments += 1

    # Experiment 13: A three-qubit GHZ state has a pure global state.
    check("GHZ global-state entropy is zero",
          np.isclose(von_neumann_entropy(rho_ghz), 0.0))
    experiments += 1

    # Experiment 14: A nonuniform mixed qubit has the expected entropy.
    probabilities = np.array([0.75, 0.25])
    rho = np.diag(probabilities)

    expected = -np.sum(probabilities * np.log2(probabilities))

    check("Nonuniform mixed-state entropy matches analytical result",
          np.isclose(von_neumann_entropy(rho), expected))
    experiments += 1

    print()
    print(f"Scientific validation complete: {experiments}/{experiments} passed.")


if __name__ == "__main__":
    main()
