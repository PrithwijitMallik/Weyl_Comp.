
"""Quantum Approximate Optimization Algorithm (QAOA) for Max-Cut.

Qubit convention:
    Qubit 0 is the most significant bit.
    The final qubit is the least significant bit.

The implementation uses a statevector simulator and a classical Adam
optimizer. It is intended for small graphs and educational experiments.
"""

import numpy as np


def _validate_graph(number_of_qubits, edges):
    """Validate and normalize an undirected graph."""
    if (
        isinstance(number_of_qubits, bool)
        or not isinstance(number_of_qubits, (int, np.integer))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    try:
        normalized_edges = [tuple(edge) for edge in edges]
    except (TypeError, ValueError):
        raise ValueError("edges must be an iterable of vertex pairs.")

    seen = set()

    for edge in normalized_edges:
        if len(edge) != 2:
            raise ValueError("Every edge must contain exactly two vertices.")

        i, j = edge

        if any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer))
            for v in (i, j)
        ):
            raise ValueError("Edge vertices must be integers.")

        if not (0 <= i < number_of_qubits and 0 <= j < number_of_qubits):
            raise ValueError("Edge vertex is outside the graph.")

        if i == j:
            raise ValueError("Self-loops are not supported.")

        canonical = tuple(sorted((int(i), int(j))))

        if canonical in seen:
            raise ValueError("Duplicate undirected edges are not supported.")

        seen.add(canonical)

    return [tuple(sorted((int(i), int(j)))) for i, j in normalized_edges]


def calculate_cut_value(bitstring, edges):
    """Calculate the number of edges crossing a binary partition."""
    bits = tuple(int(bit) for bit in bitstring)

    if any(bit not in (0, 1) for bit in bits):
        raise ValueError("bitstring must contain only zeros and ones.")

    graph_edges = _validate_graph(len(bits), edges)

    return sum(bits[i] != bits[j] for i, j in graph_edges)


def exact_max_cut(number_of_qubits, edges):
    """Find an exact Max-Cut solution by enumerating all bitstrings.

    This classical method is practical only for small graphs.
    """
    graph_edges = _validate_graph(number_of_qubits, edges)

    best_value = -1
    best_bitstring = None

    for index in range(2**number_of_qubits):
        bits = tuple(
            (index >> (number_of_qubits - 1 - q)) & 1
            for q in range(number_of_qubits)
        )

        value = calculate_cut_value(bits, graph_edges)

        if value > best_value:
            best_value = value
            best_bitstring = bits

    return {
        "cut_value": int(best_value),
        "bitstring": best_bitstring,
        "partition_0": tuple(
            i for i, bit in enumerate(best_bitstring) if bit == 0
        ),
        "partition_1": tuple(
            i for i, bit in enumerate(best_bitstring) if bit == 1
        ),
    }


def prepare_initial_state(number_of_qubits):
    """Prepare the equal superposition |+> tensor ... tensor |+>."""
    if (
        isinstance(number_of_qubits, bool)
        or not isinstance(number_of_qubits, (int, np.integer))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    dimension = 2**number_of_qubits
    return np.ones(dimension, dtype=complex) / np.sqrt(dimension)


def apply_cost_unitary(state, edges, gamma, number_of_qubits=None):
    """Apply exp(-i gamma H_C) for the Max-Cut cost Hamiltonian.

    H_C = 1/2 * sum_edges (I - Z_i Z_j).

    Each computational basis state receives a phase determined by
    its cut value.
    """
    state = np.asarray(state, dtype=complex)

    if state.ndim != 1:
        raise ValueError("state must be a one-dimensional vector.")

    if number_of_qubits is None:
        dimension = state.size

        if dimension < 2 or dimension & (dimension - 1):
            raise ValueError("State dimension must be a power of two.")

        number_of_qubits = dimension.bit_length() - 1

    graph_edges = _validate_graph(number_of_qubits, edges)

    if state.size != 2**number_of_qubits:
        raise ValueError("State dimension does not match qubit count.")

    if not np.isfinite(gamma):
        raise ValueError("gamma must be finite.")

    phases = np.empty(state.size, dtype=complex)

    for index in range(state.size):
        bits = tuple(
            (index >> (number_of_qubits - 1 - q)) & 1
            for q in range(number_of_qubits)
        )
        cut_value = calculate_cut_value(bits, graph_edges)
        phases[index] = np.exp(-1j * gamma * cut_value)

    return state * phases


def _apply_rx_to_qubit(state, qubit, beta, number_of_qubits):
    """Apply exp(-i beta X) to one qubit."""
    tensor = state.reshape((2,) * number_of_qubits)
    tensor = np.moveaxis(tensor, qubit, 0)

    cosine = np.cos(beta)
    sine = -1j * np.sin(beta)

    updated = np.empty_like(tensor)
    updated[0] = cosine * tensor[0] + sine * tensor[1]
    updated[1] = sine * tensor[0] + cosine * tensor[1]

    return np.moveaxis(updated, 0, qubit).reshape(-1)


def apply_mixer_unitary(state, beta, number_of_qubits):
    """Apply exp(-i beta H_B), where H_B = sum_i X_i."""
    if not np.isfinite(beta):
        raise ValueError("beta must be finite.")

    state = np.asarray(state, dtype=complex)

    if state.ndim != 1 or state.size != 2**number_of_qubits:
        raise ValueError("Invalid state dimension.")

    result = state.copy()

    for qubit in range(number_of_qubits):
        result = _apply_rx_to_qubit(
            result, qubit, beta, number_of_qubits
        )

    return result


def qaoa_state(number_of_qubits, edges, gammas, betas):
    """Construct the QAOA state for p layers."""
    graph_edges = _validate_graph(number_of_qubits, edges)

    gammas = np.asarray(gammas, dtype=float)
    betas = np.asarray(betas, dtype=float)

    if gammas.ndim != 1 or betas.ndim != 1:
        raise ValueError("gammas and betas must be one-dimensional.")

    if gammas.size == 0 or gammas.size != betas.size:
        raise ValueError("gammas and betas must have equal nonzero length.")

    if not np.all(np.isfinite(gammas)) or not np.all(np.isfinite(betas)):
        raise ValueError("QAOA parameters must be finite.")

    state = prepare_initial_state(number_of_qubits)

    for gamma, beta in zip(gammas, betas):
        state = apply_cost_unitary(
            state, graph_edges, gamma, number_of_qubits
        )
        state = apply_mixer_unitary(
            state, beta, number_of_qubits
        )

    return state


def qaoa_energy(number_of_qubits, edges, gammas, betas):
    """Calculate the expected Max-Cut value of a QAOA state."""
    graph_edges = _validate_graph(number_of_qubits, edges)
    state = qaoa_state(number_of_qubits, graph_edges, gammas, betas)

    probabilities = np.abs(state) ** 2
    expected_cut = 0.0

    for index, probability in enumerate(probabilities):
        bits = tuple(
            (index >> (number_of_qubits - 1 - q)) & 1
            for q in range(number_of_qubits)
        )
        expected_cut += probability * calculate_cut_value(
            bits, graph_edges
        )

    return float(expected_cut)


def sample_qaoa(number_of_qubits, edges, gammas, betas, shots=1000, seed=None):
    """Sample bitstrings from the final QAOA probability distribution."""
    if (
        isinstance(shots, bool)
        or not isinstance(shots, (int, np.integer))
        or shots < 1
    ):
        raise ValueError("shots must be a positive integer.")

    graph_edges = _validate_graph(number_of_qubits, edges)
    state = qaoa_state(number_of_qubits, graph_edges, gammas, betas)
    probabilities = np.abs(state) ** 2
    probabilities = probabilities / probabilities.sum()

    rng = np.random.default_rng(seed)
    outcomes = rng.choice(len(probabilities), size=shots, p=probabilities)

    counts = {}

    for index in outcomes:
        bits = "".join(
            str((index >> (number_of_qubits - 1 - q)) & 1)
            for q in range(number_of_qubits)
        )
        counts[bits] = counts.get(bits, 0) + 1

    return counts


def _finite_difference_gradient(objective, parameters, epsilon=1e-6):
    """Central finite-difference gradient."""
    gradient = np.zeros_like(parameters, dtype=float)

    for index in range(parameters.size):
        plus = parameters.copy()
        minus = parameters.copy()

        plus[index] += epsilon
        minus[index] -= epsilon

        gradient[index] = (
            objective(plus) - objective(minus)
        ) / (2 * epsilon)

    return gradient


def run_qaoa(
    number_of_qubits,
    edges,
    layers=1,
    max_iterations=300,
    learning_rate=0.03,
    tolerance=1e-7,
    seed=42,
):
    """Optimize QAOA parameters using Adam.

    Returns the best parameters found, expected cut, exact classical
    optimum, final state, and optimization history.
    """
    graph_edges = _validate_graph(number_of_qubits, edges)

    if not graph_edges:
        raise ValueError("QAOA requires at least one graph edge.")

    if (
        isinstance(layers, bool)
        or not isinstance(layers, (int, np.integer))
        or layers < 1
    ):
        raise ValueError("layers must be a positive integer.")

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer.")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite.")

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be nonnegative and finite.")

    rng = np.random.default_rng(seed)

    # Parameter layout: [gamma_0 ... gamma_p, beta_0 ... beta_p].
    parameters = np.concatenate((
        rng.uniform(0.1, 1.0, layers),
        rng.uniform(0.1, 0.8, layers),
    ))

    def objective(values):
        gammas = values[:layers]
        betas = values[layers:]
        # Adam minimizes the negative expected cut.
        return -qaoa_energy(
            number_of_qubits, graph_edges, gammas, betas
        )

    first_moment = np.zeros_like(parameters)
    second_moment = np.zeros_like(parameters)

    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    history = []
    best_parameters = parameters.copy()
    best_energy = -objective(parameters)
    converged = False

    for iteration in range(1, max_iterations + 1):
        gradient = _finite_difference_gradient(objective, parameters)

        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        second_moment = (
            beta2 * second_moment + (1 - beta2) * gradient**2
        )

        corrected_first = first_moment / (1 - beta1**iteration)
        corrected_second = second_moment / (1 - beta2**iteration)

        parameters -= (
            learning_rate
            * corrected_first
            / (np.sqrt(corrected_second) + epsilon)
        )

        current_energy = -objective(parameters)
        history.append(current_energy)

        if current_energy > best_energy:
            best_energy = current_energy
            best_parameters = parameters.copy()

        if np.linalg.norm(gradient) < tolerance:
            converged = True
            break

    gammas = best_parameters[:layers]
    betas = best_parameters[layers:]

    final_state = qaoa_state(
        number_of_qubits, graph_edges, gammas, betas
    )
    exact = exact_max_cut(number_of_qubits, graph_edges)

    return {
        "expected_cut": float(best_energy),
        "exact_cut": exact["cut_value"],
        "approximation_ratio": (
            float(best_energy / exact["cut_value"])
            if exact["cut_value"] > 0 else 1.0
        ),
        "gammas": gammas.copy(),
        "betas": betas.copy(),
        "state": final_state,
        "history": history,
        "iterations": len(history),
        "converged": converged,
        "layers": int(layers),
        "number_of_qubits": int(number_of_qubits),
        "exact_solution": exact,
    }
