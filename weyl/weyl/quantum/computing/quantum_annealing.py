
"""Idealized statevector quantum annealing for the Max-Cut problem.

The simulation uses a time-dependent Hamiltonian:

    H(s) = A(s) H_B + B(s) H_P

where:
    H_B = -sum_i X_i
    H_P = -1/2 sum_(i,j) (I - Z_i Z_j)

The initial state is the ground state of H_B, |+> tensor n.
The final problem Hamiltonian has ground states corresponding to
maximum cuts.

Qubit 0 is the most significant bit.
The final qubit is the least significant bit.

This is an idealized numerical simulation, not a hardware model.
"""

import numpy as np


def _validate_graph(number_of_qubits, edges):
    """Validate and normalize a simple undirected graph."""
    if (
        isinstance(number_of_qubits, bool)
        or not isinstance(number_of_qubits, (int, np.integer))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    try:
        edge_list = [tuple(edge) for edge in edges]
    except (TypeError, ValueError):
        raise ValueError("edges must be an iterable of vertex pairs.")

    normalized = []
    seen = set()

    for edge in edge_list:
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

        edge = tuple(sorted((int(i), int(j))))

        if edge in seen:
            raise ValueError("Duplicate undirected edges are not supported.")

        seen.add(edge)
        normalized.append(edge)

    return normalized


def calculate_cut_value(bitstring, edges):
    """Return the number of graph edges crossing a binary partition."""
    bits = tuple(int(bit) for bit in bitstring)

    if not bits or any(bit not in (0, 1) for bit in bits):
        raise ValueError("bitstring must contain one or more binary values.")

    graph_edges = _validate_graph(len(bits), edges)
    return sum(bits[i] != bits[j] for i, j in graph_edges)


def exact_max_cut(number_of_qubits, edges):
    """Find an exact Max-Cut solution by classical enumeration."""
    graph_edges = _validate_graph(number_of_qubits, edges)

    best_value = -1
    best_bits = None

    for index in range(2**number_of_qubits):
        bits = tuple(
            (index >> (number_of_qubits - 1 - q)) & 1
            for q in range(number_of_qubits)
        )
        value = calculate_cut_value(bits, graph_edges)

        if value > best_value:
            best_value = value
            best_bits = bits

    return {
        "cut_value": int(best_value),
        "bitstring": best_bits,
        "partition_0": tuple(
            i for i, bit in enumerate(best_bits) if bit == 0
        ),
        "partition_1": tuple(
            i for i, bit in enumerate(best_bits) if bit == 1
        ),
    }


def annealing_schedule(s):
    """Return linear interpolation coefficients A(s), B(s).

    s must lie between zero and one.
    A(0)=1, B(0)=0; A(1)=0, B(1)=1.
    """
    if not np.isfinite(s) or not 0 <= s <= 1:
        raise ValueError("s must be finite and between zero and one.")

    return 1.0 - float(s), float(s)


def build_mixer_hamiltonian(number_of_qubits):
    """Build H_B = -sum_i X_i as a dense matrix."""
    if (
        isinstance(number_of_qubits, bool)
        or not isinstance(number_of_qubits, (int, np.integer))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    dimension = 2**number_of_qubits
    hamiltonian = np.zeros((dimension, dimension), dtype=complex)

    for index in range(dimension):
        for qubit in range(number_of_qubits):
            mask = 1 << (number_of_qubits - 1 - qubit)
            flipped_index = index ^ mask
            hamiltonian[index, flipped_index] -= 1.0

    return hamiltonian


def build_problem_hamiltonian(number_of_qubits, edges):
    """Build the diagonal Max-Cut problem Hamiltonian H_P = -C."""
    graph_edges = _validate_graph(number_of_qubits, edges)
    dimension = 2**number_of_qubits
    diagonal = np.empty(dimension, dtype=float)

    for index in range(dimension):
        bits = tuple(
            (index >> (number_of_qubits - 1 - q)) & 1
            for q in range(number_of_qubits)
        )
        diagonal[index] = -calculate_cut_value(bits, graph_edges)

    return np.diag(diagonal).astype(complex)


def build_annealing_hamiltonian(
    number_of_qubits, edges, s
):
    """Build H(s) = A(s) H_B + B(s) H_P."""
    a, b = annealing_schedule(s)
    mixer = build_mixer_hamiltonian(number_of_qubits)
    problem = build_problem_hamiltonian(number_of_qubits, edges)

    return a * mixer + b * problem


def prepare_initial_state(number_of_qubits):
    """Prepare the ground state |+> tensor n of the mixer Hamiltonian."""
    if (
        isinstance(number_of_qubits, bool)
        or not isinstance(number_of_qubits, (int, np.integer))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    dimension = 2**number_of_qubits
    return np.ones(dimension, dtype=complex) / np.sqrt(dimension)


def _evolve_constant_hamiltonian(state, hamiltonian, duration):
    """Apply exp(-i H duration) using exact dense diagonalization."""
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)

    transformed = eigenvectors.conj().T @ state
    transformed *= np.exp(-1j * eigenvalues * duration)

    return eigenvectors @ transformed


def simulate_quantum_annealing(
    number_of_qubits,
    edges,
    total_time=10.0,
    time_steps=200,
):
    """Simulate a linear quantum annealing schedule.

    The time-dependent Schrödinger equation is integrated using a
    piecewise-constant midpoint approximation to the Hamiltonian.

    Returns the final state, measurement probabilities, expected cut,
    optimal-cut probability, exact classical solution, and history.
    """
    graph_edges = _validate_graph(number_of_qubits, edges)

    if not graph_edges:
        raise ValueError("Quantum annealing requires at least one edge.")

    if not np.isfinite(total_time) or total_time <= 0:
        raise ValueError("total_time must be positive and finite.")

    if (
        isinstance(time_steps, bool)
        or not isinstance(time_steps, (int, np.integer))
        or time_steps < 1
    ):
        raise ValueError("time_steps must be a positive integer.")

    mixer = build_mixer_hamiltonian(number_of_qubits)
    problem = build_problem_hamiltonian(number_of_qubits, graph_edges)

    state = prepare_initial_state(number_of_qubits)
    dt = float(total_time) / int(time_steps)

    history = []
    schedule_history = []

    for step in range(int(time_steps)):
        # Midpoint approximation to the time-dependent Hamiltonian.
        s = (step + 0.5) / time_steps
        a, b = annealing_schedule(s)
        hamiltonian = a * mixer + b * problem

        state = _evolve_constant_hamiltonian(
            state, hamiltonian, dt
        )

        state = state / np.linalg.norm(state)

        probabilities = np.abs(state) ** 2
        expected_problem_energy = float(
            np.real(np.vdot(state, problem @ state))
        )

        history.append(-expected_problem_energy)
        schedule_history.append({
            "s": float(s),
            "A": a,
            "B": b,
        })

    probabilities = np.abs(state) ** 2
    probabilities = probabilities / probabilities.sum()

    cut_values = np.empty(2**number_of_qubits, dtype=float)

    for index in range(2**number_of_qubits):
        bits = tuple(
            (index >> (number_of_qubits - 1 - q)) & 1
            for q in range(number_of_qubits)
        )
        cut_values[index] = calculate_cut_value(bits, graph_edges)

    expected_cut = float(np.dot(probabilities, cut_values))
    exact = exact_max_cut(number_of_qubits, graph_edges)

    optimal_probability = float(
        probabilities[cut_values == exact["cut_value"]].sum()
    )

    return {
        "state": state,
        "probabilities": probabilities,
        "expected_cut": expected_cut,
        "optimal_probability": optimal_probability,
        "exact_cut": exact["cut_value"],
        "exact_solution": exact,
        "history": history,
        "schedule": schedule_history,
        "total_time": float(total_time),
        "time_steps": int(time_steps),
        "number_of_qubits": int(number_of_qubits),
        "norm": float(np.linalg.norm(state)),
    }


def sample_quantum_annealing(
    result,
    edges,
    shots=1000,
    seed=None,
):
    """Sample bitstrings from a simulation result's final distribution."""
    if not isinstance(result, dict) or "probabilities" not in result:
        raise ValueError("result must come from simulate_quantum_annealing.")

    probabilities = np.asarray(result["probabilities"], dtype=float)

    if probabilities.ndim != 1 or probabilities.size < 2:
        raise ValueError("Invalid probability distribution.")

    number_of_qubits = probabilities.size.bit_length() - 1

    if probabilities.size != 2**number_of_qubits:
        raise ValueError("Probability count must be a power of two.")

    graph_edges = _validate_graph(number_of_qubits, edges)

    if (
        isinstance(shots, bool)
        or not isinstance(shots, (int, np.integer))
        or shots < 1
    ):
        raise ValueError("shots must be a positive integer.")

    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1.0)
    ):
        raise ValueError("Invalid probability distribution.")

    rng = np.random.default_rng(seed)
    outcomes = rng.choice(
        probabilities.size,
        size=int(shots),
        p=probabilities,
    )

    counts = {}

    for index in outcomes:
        bits = "".join(
            str((index >> (number_of_qubits - 1 - q)) & 1)
            for q in range(number_of_qubits)
        )
        counts[bits] = counts.get(bits, 0) + 1

    return counts


def run_quantum_annealing(
    number_of_qubits,
    edges,
    total_time=10.0,
    time_steps=200,
    shots=1000,
    seed=None,
):
    """Run annealing, sample its final state, and report the best sample."""
    result = simulate_quantum_annealing(
        number_of_qubits,
        edges,
        total_time=total_time,
        time_steps=time_steps,
    )

    counts = sample_quantum_annealing(
        result, edges, shots=shots, seed=seed
    )

    best_bitstring = max(
        counts,
        key=lambda bits: (
            calculate_cut_value(
                tuple(int(bit) for bit in bits), edges
            ),
            counts[bits],
        ),
    )

    result["counts"] = counts
    result["best_sample"] = best_bitstring
    result["best_sample_cut"] = calculate_cut_value(
        tuple(int(bit) for bit in best_bitstring), edges
    )

    return result
