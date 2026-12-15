import numpy as np

from .circuits import QuantumCircuit
from .gates import HADAMARD
from .qft import build_inverse_qft_circuit
from .simulator import simulate_circuit


def _validate_qubit_count(number_of_qubits, name):
    if (
        not isinstance(number_of_qubits, (int, np.integer))
        or isinstance(number_of_qubits, (bool, np.bool_))
        or number_of_qubits < 1
    ):
        raise ValueError(f"{name} must be a positive integer.")


def _validate_marked_states(number_of_search_qubits, marked_states):
    _validate_qubit_count(
        number_of_search_qubits,
        "number_of_search_qubits"
    )

    if not isinstance(marked_states, (list, tuple, set)):
        raise ValueError("marked_states must be a list, tuple, or set.")

    dimension = 2 ** number_of_search_qubits
    states = list(marked_states)

    for state in states:
        if (
            not isinstance(state, (int, np.integer))
            or isinstance(state, (bool, np.bool_))
            or state < 0
            or state >= dimension
        ):
            raise ValueError("A marked state is outside the search space.")

    if len(set(states)) != len(states):
        raise ValueError("Marked states must be unique.")

    return sorted(int(state) for state in states)


def build_counting_oracle(number_of_search_qubits, marked_states):
    """
    Construct the phase oracle used by Quantum Counting.

    Unlike the original Grover search helper, this function permits
    zero marked states and permits every state to be marked.
    """

    states = _validate_marked_states(
        number_of_search_qubits,
        marked_states
    )

    dimension = 2 ** number_of_search_qubits
    diagonal = np.ones(dimension, dtype=complex)

    diagonal[states] = -1.0

    return np.diag(diagonal)


def build_counting_diffusion(number_of_search_qubits):
    """Construct the inversion-about-the-mean diffusion operator."""

    _validate_qubit_count(
        number_of_search_qubits,
        "number_of_search_qubits"
    )

    dimension = 2 ** number_of_search_qubits

    uniform_state = (
        np.ones(dimension, dtype=complex) / np.sqrt(dimension)
    )

    return (
        2 * np.outer(uniform_state, uniform_state.conj())
        - np.eye(dimension, dtype=complex)
    )


def build_grover_operator(number_of_search_qubits, marked_states):
    """
    Construct the Grover operator G = D O.

    O is the phase oracle and D is the diffusion operator.
    """

    oracle = build_counting_oracle(
        number_of_search_qubits,
        marked_states
    )

    diffusion = build_counting_diffusion(
        number_of_search_qubits
    )

    return diffusion @ oracle


def build_controlled_grover_power(grover_operator, power):
    """
    Construct controlled G^power.

    The control qubit is the most significant subsystem.
    """

    operator = np.asarray(grover_operator, dtype=complex)

    if (
        operator.ndim != 2
        or operator.shape[0] != operator.shape[1]
        or operator.shape[0] < 2
        or operator.shape[0] & (operator.shape[0] - 1)
    ):
        raise ValueError(
            "Grover operator must be a square power-of-two matrix."
        )

    if not np.all(np.isfinite(operator)):
        raise ValueError("Grover operator must contain finite values.")

    if not np.allclose(
        operator.conj().T @ operator,
        np.eye(operator.shape[0])
    ):
        raise ValueError("Grover operator must be unitary.")

    if (
        not isinstance(power, (int, np.integer))
        or isinstance(power, (bool, np.bool_))
        or power < 1
    ):
        raise ValueError("power must be a positive integer.")

    powered_operator = np.linalg.matrix_power(operator, int(power))

    dimension = operator.shape[0]

    controlled = np.zeros(
        (2 * dimension, 2 * dimension),
        dtype=complex
    )

    controlled[:dimension, :dimension] = np.eye(dimension)
    controlled[dimension:, dimension:] = powered_operator

    return controlled


def build_quantum_counting_circuit(
    number_of_search_qubits,
    marked_states,
    number_of_counting_qubits
):
    """
    Construct the Quantum Counting circuit.

    Register layout:
        0 ... m-1: counting register
        m ... m+n-1: search register

    Here m is the number of counting qubits and n is the number
    of search qubits.

    Qubit 0 is the most significant qubit.
    """

    _validate_qubit_count(
        number_of_counting_qubits,
        "number_of_counting_qubits"
    )

    states = _validate_marked_states(
        number_of_search_qubits,
        marked_states
    )

    number_of_search_states = 2 ** number_of_search_qubits

    grover_operator = build_grover_operator(
        number_of_search_qubits,
        states
    )

    total_qubits = (
        number_of_counting_qubits + number_of_search_qubits
    )

    circuit = QuantumCircuit(total_qubits)

    # Prepare both registers in uniform superposition.
    for qubit in range(total_qubits):
        circuit.add_single_qubit_gate(HADAMARD, qubit)

    # Apply controlled powers G^(2^j).
    # The reversed order follows the existing QPE implementation.
    search_qubits = tuple(
        range(
            number_of_counting_qubits,
            total_qubits
        )
    )

    for control_qubit, exponent in enumerate(
        reversed(range(number_of_counting_qubits))
    ):
        power = 2 ** exponent

        controlled_power = build_controlled_grover_power(
            grover_operator,
            power
        )

        circuit.add_multi_qubit_gate(
            controlled_power,
            (control_qubit,) + search_qubits
        )

    # Apply inverse QFT to the counting register.
    inverse_qft = build_inverse_qft_circuit(
        number_of_counting_qubits
    )

    for operation in inverse_qft.operations:
        if operation[0] == "single":
            _, gate, target = operation

            circuit.add_single_qubit_gate(
                gate,
                target
            )

        elif operation[0] == "two":
            _, gate, targets = operation

            circuit.add_two_qubit_gate(
                gate,
                targets
            )

        elif operation[0] == "multi":
            _, gate, targets = operation

            circuit.add_multi_qubit_gate(
                gate,
                targets
            )

        else:
            raise ValueError("Unknown inverse QFT operation.")

    return circuit


def estimate_marked_states_from_phase(
    phase,
    number_of_search_qubits
):
    """
    Convert a measured QPE phase into an estimate of marked states.

    M = N sin^2(pi * min(phi, 1 - phi))

    The complementary phases phi and 1-phi correspond to the
    two eigenvalues of the Grover operator.
    """

    _validate_qubit_count(
        number_of_search_qubits,
        "number_of_search_qubits"
    )

    if (
        not isinstance(phase, (int, float, np.integer, np.floating))
        or not np.isfinite(phase)
        or not 0.0 <= phase <= 1.0
    ):
        raise ValueError("phase must be finite and between 0 and 1.")

    folded_phase = min(float(phase), 1.0 - float(phase))

    number_of_states = 2 ** number_of_search_qubits

    estimate = (
        number_of_states
        * np.sin(np.pi * folded_phase) ** 2
    )

    return float(np.clip(estimate, 0.0, number_of_states))


def simulate_quantum_counting(
    number_of_search_qubits,
    marked_states,
    number_of_counting_qubits
):
    """
    Simulate Quantum Counting using the statevector circuit simulator.

    Returns the complete statevector and the marginal probability
    distribution of the counting register.
    """

    states = _validate_marked_states(
        number_of_search_qubits,
        marked_states
    )

    circuit = build_quantum_counting_circuit(
        number_of_search_qubits,
        states,
        number_of_counting_qubits
    )

    final_state = simulate_circuit(circuit)

    number_of_counting_states = 2 ** number_of_counting_qubits
    number_of_search_states = 2 ** number_of_search_qubits

    full_probabilities = np.abs(final_state) ** 2

    counting_probabilities = np.zeros(
        number_of_counting_states,
        dtype=float
    )

    basis_indices = np.arange(final_state.size)

    counting_indices = (
        basis_indices // number_of_search_states
    )

    np.add.at(
        counting_probabilities,
        counting_indices,
        full_probabilities
    )

    counting_probabilities = np.maximum(
        counting_probabilities,
        0.0
    )

    total_probability = np.sum(counting_probabilities)

    if not np.isclose(total_probability, 1.0):
        raise RuntimeError(
            "Quantum Counting probabilities do not sum to one."
        )

    counting_probabilities /= total_probability

    phase_resolution = 1.0 / number_of_counting_states

    phase_estimates = (
        np.arange(number_of_counting_states)
        * phase_resolution
    )

    marked_state_estimates = np.array([
        estimate_marked_states_from_phase(
            phase,
            number_of_search_qubits
        )
        for phase in phase_estimates
    ])

    expected_estimate = float(
        np.dot(
            counting_probabilities,
            marked_state_estimates
        )
    )

    most_likely_integer = int(
        np.argmax(counting_probabilities)
    )

    most_likely_phase = (
        most_likely_integer / number_of_counting_states
    )

    most_likely_estimate = estimate_marked_states_from_phase(
        most_likely_phase,
        number_of_search_qubits
    )

    return {
        "state": final_state,
        "circuit": circuit,
        "probabilities": counting_probabilities,
        "phase_estimates": phase_estimates,
        "marked_state_estimates": marked_state_estimates,
        "estimated_marked_states": expected_estimate,
        "most_likely_estimate": most_likely_estimate,
        "most_likely_phase": most_likely_phase,
        "most_likely_integer": most_likely_integer,
        "number_of_search_qubits": number_of_search_qubits,
        "number_of_search_states": number_of_search_states,
        "number_of_marked_states": len(states),
        "number_of_counting_qubits": number_of_counting_qubits,
        "phase_resolution": phase_resolution,
    }


def sample_quantum_counting(
    number_of_search_qubits,
    marked_states,
    number_of_counting_qubits,
    shots=1000,
    seed=None
):
    """
    Sample the counting register and calculate marked-state estimates.

    Returns individual phase outcomes, their frequencies, and
    statistical summaries of the estimated number of marked states.
    """

    if (
        not isinstance(shots, (int, np.integer))
        or isinstance(shots, (bool, np.bool_))
        or shots < 1
    ):
        raise ValueError("shots must be a positive integer.")

    result = simulate_quantum_counting(
        number_of_search_qubits,
        marked_states,
        number_of_counting_qubits
    )

    rng = np.random.default_rng(seed)

    measurement_integers = rng.choice(
        len(result["probabilities"]),
        size=int(shots),
        p=result["probabilities"]
    )

    phase_resolution = result["phase_resolution"]

    measured_phases = (
        measurement_integers * phase_resolution
    )

    estimates = np.array([
        estimate_marked_states_from_phase(
            phase,
            number_of_search_qubits
        )
        for phase in measured_phases
    ])

    unique_integers, frequencies = np.unique(
        measurement_integers,
        return_counts=True
    )

    measurement_counts = {
        int(integer): int(frequency)
        for integer, frequency in zip(
            unique_integers,
            frequencies
        )
    }

    return {
        **result,
        "shots": int(shots),
        "measurement_integers": measurement_integers,
        "measurement_phases": measured_phases,
        "estimates": estimates,
        "measurement_counts": measurement_counts,
        "sample_mean": float(np.mean(estimates)),
        "sample_std": float(np.std(estimates)),
        "sample_median": float(np.median(estimates)),
    }


def run_quantum_counting(
    number_of_search_qubits,
    marked_states,
    number_of_counting_qubits,
    shots=1000,
    seed=None
):
    """Run a complete sampled Quantum Counting experiment."""

    return sample_quantum_counting(
        number_of_search_qubits,
        marked_states,
        number_of_counting_qubits,
        shots=shots,
        seed=seed
    )