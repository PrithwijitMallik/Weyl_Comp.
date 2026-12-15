# Hamiltonian Simulation

## Overview

Weyl provides numerical simulation of quantum systems evolving under time-independent Hermitian Hamiltonians.

The implementation uses NumPy's Hermitian eigendecomposition to calculate quantum time evolution without requiring numerical integration.

Natural units are used throughout, with \(\hbar=1\).

## Physical foundation

The time-dependent Schrödinger equation is

\[
i\frac{d}{dt}|\psi(t)\rangle=H|\psi(t)\rangle.
\]

For a time-independent Hamiltonian, the solution is

\[
|\psi(t)\rangle=U(t)|\psi(0)\rangle,
\]

where

\[
U(t)=e^{-iHt}.
\]

A Hermitian Hamiltonian has a spectral decomposition

\[
H=V D V^\dagger,
\]

where \(D\) contains the real eigenvalues and \(V\) contains orthonormal eigenvectors.

Therefore,

\[
U(t)=V e^{-iDt}V^\dagger.
\]

This approach provides direct numerical evolution and preserves unitarity up to floating-point precision.

## Implemented functionality

### Hamiltonian validation

`validate_hamiltonian(hamiltonian, tolerance=1e-10)`

Checks that a Hamiltonian is a finite, square, Hermitian numeric matrix.

### Time-evolution operator

`build_time_evolution_operator(hamiltonian, time)`

Constructs the unitary time-evolution operator.

### Single-time simulation

`simulate_hamiltonian_evolution(hamiltonian, initial_state, time)`

Evolves a normalized initial state and returns:

- Final quantum state.
- Time-evolution operator.
- Hamiltonian and initial state.
- Simulation time.
- Energy expectation.
- Energy variance.

### Multiple-time simulation

`simulate_hamiltonian_evolution_steps(hamiltonian, initial_state, times)`

Calculates states and evolution operators at multiple time points. Each state is calculated directly from the original initial state rather than by accumulating numerical integration steps.

Returns the time array, states, unitaries, energy expectations, energy variances, Hamiltonian, and initial state.

### Energy expectation

`calculate_energy_expectation(hamiltonian, state)`

Calculates

\[
\langle H\rangle=\langle\psi|H|\psi\rangle.
\]

### Energy variance

`calculate_energy_variance(hamiltonian,