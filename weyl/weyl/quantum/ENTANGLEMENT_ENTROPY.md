
# Entanglement Entropy

## Overview

Weyl provides tools for calculating von Neumann entropy, reduced-state entropy, bipartite entanglement entropy, purity, and linear entropy.

These tools operate on density matrices and build on the density-matrix validation and partial-trace functionality.

## Mathematical foundations

### Von Neumann entropy

For a density matrix rho, the von Neumann entropy is

    S(rho) = -Tr(rho log2(rho))

If lambda_i are the eigenvalues of rho:

    S(rho) = -sum_i lambda_i log2(lambda_i)

The convention is:

    0 log2(0) = 0

Entropy is measured in bits.

For a pure state:

    S(rho) = 0

For a maximally mixed state of dimension d:

    S(rho) = log2(d)

### Reduced-state entropy

For a composite system A and B:

    rho_A = Tr_B(rho_AB)

The entropy of subsystem A is:

    S_A = -Tr(rho_A log2(rho_A))

Weyl uses its partial-trace implementation to calculate reduced density matrices.

### Bipartite entanglement entropy

For a pure bipartite global state:

    S_A = S_B

A product state has zero entanglement entropy.

A maximally entangled pair of qubits has one bit of entanglement entropy.

The bipartite entanglement entropy function requires a pure global state. It does not interpret the entropy of a mixed global state as a general measure of entanglement.

### Purity

Purity is defined as:

    gamma = Tr(rho^2)

A pure state has purity 1.

A maximally mixed state of dimension d has purity 1/d.

For a pure bipartite global state, a reduced subsystem with purity below 1 indicates entanglement.

### Linear entropy

Linear entropy is:

    S_L = 1 - Tr(rho^2)

It is a convenient measure of mixedness, but it is not the von Neumann entropy.

## Public API

### von_neumann_entropy

    von_neumann_entropy(density_matrix, tolerance=1e-10)

Calculates the von Neumann entropy in bits.

### reduced_state_entropy

    reduced_state_entropy(
        density_matrix,
        subsystem_dimensions,
        keep,
        tolerance=1e-10
    )

Calculates the entropy of a reduced state.

Subsystem indices are zero-based. The first subsystem is the leftmost tensor factor.

### bipartite_entanglement_entropy

    bipartite_entanglement_entropy(
        density_matrix,
        subsystem_dimensions,
        subsystem=0,
        tolerance=1e-10
    )

Calculates entanglement entropy for a pure bipartite global state.

Exactly two subsystems are required.

### reduced_state_purity

    reduced_state_purity(
        density_matrix,
        subsystem_dimensions,
        keep,
        tolerance=1e-10
    )

Calculates the purity of a selected reduced state.

### linear_entropy

    linear_entropy(density_matrix, tolerance=1e-10)

Calculates linear entropy.

### is_entangled_pure_state

    is_entangled_pure_state(
        density_matrix,
        subsystem_dimensions,
        subsystem=0,
        tolerance=1e-10
    )

Checks whether a pure bipartite state is entangled, using the purity of a reduced subsystem.

## Scientific validation

The implementation was checked against:

- Pure-state entropy.
- Maximally mixed qubit entropy.
- Four-dimensional maximally mixed entropy.
- Bell-state entanglement entropy.
- Equality of the two Bell-state reduced entropies.
- Bell-state reduced purity.
- Product-state entropy and separability.
- Complex-phase Bell states.
- Linear entropy.
- Three-qubit GHZ reduced-state entropy.
- Nonuniform mixed-state entropy.

Automated test suite: 29 tests passed.

Manual scientific validation: 14 experiments passed.

## Numerical considerations

- Density matrices are validated before entropy calculations.
- Eigenvalues are obtained using a Hermitian eigensolver.
- Tiny eigenvalues close to zero are treated as zero.
- Zero eigenvalues contribute zero to entropy.
- A configurable positive numerical tolerance is used.
- Small floating-point entropy values are returned as zero.

## Scope and limitations

The bipartite entanglement entropy and pure-state entanglement check apply to pure global states.

For mixed bipartite states, a nonzero reduced-state entropy alone does not establish entanglement. Additional methods, such as partial-transpose criteria or entanglement measures, are needed.

This module does not yet implement those mixed-state entanglement measures.
