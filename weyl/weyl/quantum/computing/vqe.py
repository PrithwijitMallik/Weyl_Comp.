
"""Variational Quantum Eigensolver (VQE).

A NumPy-only implementation for small dense Hamiltonians.
Uses a hardware-efficient Ry-Rz ansatz and a finite-difference
Adam optimizer. Qubit 0 is the most significant bit.
"""

import numpy as np


def _validate_hamiltonian(hamiltonian):
    hamiltonian = np.asarray(hamiltonian, dtype=complex)

    if hamiltonian.ndim != 2 or hamiltonian.shape[0] != hamiltonian.shape[1]:
        raise ValueError("Hamiltonian must be a square matrix.")

    dimension = hamiltonian.shape[0]

    if dimension == 0 or dimension & (dimension - 1):
        raise ValueError("Hamiltonian dimension must be a power of two.")

    if not np.all(np.isfinite(hamiltonian)):
        raise ValueError("Hamiltonian must contain finite values.")

    if not np.allclose(hamiltonian, hamiltonian.conj().T):
        raise ValueError("Hamiltonian must be Hermitian.")

    return hamiltonian


def _apply_single_qubit_gate(state, gate, qubit, number_of_qubits):
    tensor = state.reshape([2] * number_of_qubits)
    tensor = np.moveaxis(tensor, qubit, 0)
    tensor = gate @ tensor.reshape(2, -1)
    tensor = tensor.reshape([2] * number_of_qubits)
    tensor = np.moveaxis(tensor, 0, qubit)
    return tensor.reshape(-1)


def _apply_cnot(state, control, target, number_of_qubits):
    result = np.zeros_like(state)
    control_mask = 1 << (number_of_qubits - 1 - control)
    target_mask = 1 << (number_of_qubits - 1 - target)

    for index, amplitude in enumerate(state):
        destination = index
        if index & control_mask:
            destination ^= target_mask
        result[destination] = amplitude

    return result


def hardware_efficient_ansatz(parameters, number_of_qubits):
    """Prepare a parameterized Ry-Rz circuit with a CNOT chain."""
    parameters = np.asarray(parameters, dtype=float)

    if parameters.ndim != 3 or parameters.shape[1:] != (
        number_of_qubits, 2
    ):
        raise ValueError(
            "Parameters must have shape (layers, number_of_qubits, 2)."
        )

    if not np.all(np.isfinite(parameters)):
        raise ValueError("Parameters must be finite.")

    if number_of_qubits <= 0:
        raise ValueError("number_of_qubits must be positive.")

    state = np.zeros(2**number_of_qubits, dtype=complex)
    state[0] = 1.0

    for layer in parameters:
        for qubit in range(number_of_qubits):
            theta, phi = layer[qubit]

            ry = np.array([
                [np.cos(theta / 2), -np.sin(theta / 2)],
                [np.sin(theta / 2), np.cos(theta / 2)],
            ], dtype=complex)

            rz = np.array([
                [np.exp(-1j * phi / 2), 0],
                [0, np.exp(1j * phi / 2)],
            ], dtype=complex)

            state = _apply_single_qubit_gate(
                state, ry, qubit, number_of_qubits
            )
            state = _apply_single_qubit_gate(
                state, rz, qubit, number_of_qubits
            )

        for qubit in range(number_of_qubits - 1):
            state = _apply_cnot(
                state, qubit, qubit + 1, number_of_qubits
            )

    return state


def calculate_energy(hamiltonian, state):
    """Calculate the real expectation value <psi|H|psi>."""
    hamiltonian = _validate_hamiltonian(hamiltonian)
    state = np.asarray(state, dtype=complex)

    if state.ndim != 1 or state.size != hamiltonian.shape[0]:
        raise ValueError("State dimension does not match Hamiltonian.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    norm = np.linalg.norm(state)
    if not np.isclose(norm, 1.0):
        raise ValueError("State must be normalized.")

    energy = np.vdot(state, hamiltonian @ state)
    return float(np.real_if_close(energy).real)


def vqe_energy(hamiltonian, parameters):
    """Evaluate the energy of the hardware-efficient ansatz."""
    hamiltonian = _validate_hamiltonian(hamiltonian)
    number_of_qubits = int(np.log2(hamiltonian.shape[0]))

    state = hardware_efficient_ansatz(parameters, number_of_qubits)
    return calculate_energy(hamiltonian, state)


def _finite_difference_gradient(hamiltonian, parameters, epsilon=1e-6):
    gradient = np.zeros_like(parameters)

    for index in np.ndindex(parameters.shape):
        plus = parameters.copy()
        minus = parameters.copy()

        plus[index] += epsilon
        minus[index] -= epsilon

        gradient[index] = (
            vqe_energy(hamiltonian, plus)
            - vqe_energy(hamiltonian, minus)
        ) / (2 * epsilon)

    return gradient


def exact_ground_state_energy(hamiltonian):
    """Return the exact lowest eigenvalue for validation."""
    hamiltonian = _validate_hamiltonian(hamiltonian)
    return float(np.linalg.eigvalsh(hamiltonian)[0])


def run_vqe(
    hamiltonian,
    layers=2,
    max_iterations=500,
    learning_rate=0.05,
    tolerance=1e-8,
    seed=42,
):
    """Optimize ansatz parameters to estimate ground-state energy.

    Returns a dictionary containing energy, parameters, state,
    history, convergence information, and exact energy.
    """
    hamiltonian = _validate_hamiltonian(hamiltonian)

    number_of_qubits = int(np.log2(hamiltonian.shape[0]))

    if not isinstance(layers, int) or isinstance(layers, bool) or layers <= 0:
        raise ValueError("layers must be a positive integer.")

    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations <= 0
    ):
        raise ValueError("max_iterations must be a positive integer.")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite.")

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be nonnegative and finite.")

    rng = np.random.default_rng(seed)
    parameters = rng.uniform(
        -0.1, 0.1, size=(layers, number_of_qubits, 2)
    )

    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    first_moment = np.zeros_like(parameters)
    second_moment = np.zeros_like(parameters)

    history = []
    converged = False

    for iteration in range(1, max_iterations + 1):
        energy = vqe_energy(hamiltonian, parameters)
        history.append(energy)

        gradient = _finite_difference_gradient(
            hamiltonian, parameters
        )

        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        second_moment = (
            beta2 * second_moment + (1 - beta2) * gradient**2
        )

        corrected_first = first_moment / (1 - beta1**iteration)
        corrected_second = second_moment / (1 - beta2**iteration)

        parameters -= (
            learning_rate * corrected_first
            / (np.sqrt(corrected_second) + epsilon)
        )

        if np.linalg.norm(gradient) < tolerance:
            converged = True
            break

    final_state = hardware_efficient_ansatz(
        parameters, number_of_qubits
    )
    final_energy = calculate_energy(hamiltonian, final_state)
    exact_energy = exact_ground_state_energy(hamiltonian)

    history.append(final_energy)

    return {
        "energy": final_energy,
        "exact_energy": exact_energy,
        "energy_error": abs(final_energy - exact_energy),
        "parameters": parameters.copy(),
        "state": final_state.copy(),
        "history": np.asarray(history),
        "iterations": len(history) - 1,
        "converged": converged,
        "number_of_qubits": number_of_qubits,
        "layers": layers,
    }
