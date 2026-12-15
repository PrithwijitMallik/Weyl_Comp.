
import numpy as np

from .circuits import QuantumCircuit
from .gates import is_unitary


def validate_target_state(state, number_of_qubits=None):
    """
    Validate and normalize a target pure quantum state.

    The state must have dimension 2**n and unit norm.
    Qubit 0 is the most significant qubit.
    """

    state = np.asarray(state, dtype=complex)

    if state.ndim != 1:
        raise ValueError("State must be a one-dimensional vector.")

    if state.size < 2 or state.size & (state.size - 1):
        raise ValueError("State dimension must be a power of two.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite amplitudes.")

    if number_of_qubits is not None:
        if (
            not isinstance(number_of_qubits, (int, np.integer))
            or isinstance(number_of_qubits, (bool, np.bool_))
            or number_of_qubits < 1
        ):
            raise ValueError("number_of_qubits must be positive.")

        if state.size != 2 ** number_of_qubits:
            raise ValueError("State dimension does not match qubit count.")

    norm = np.linalg.norm(state)

    if not np.isclose(norm, 1.0, atol=1e-10):
        raise ValueError("Target state must be normalized.")

    return state.copy()


def prepare_single_qubit_state(alpha, beta):
    """
    Construct a normalized single-qubit state.

    |psi> = alpha|0> + beta|1>
    """

    state = np.asarray([alpha, beta], dtype=complex)

    return validate_target_state(state, 1)


def build_state_preparation_unitary(target_state):
    """
    Construct a unitary U satisfying U|0...0> = |target_state>.

    The first column of U is the target state. Remaining columns
    are obtained by completing an orthonormal basis using QR
    decomposition.

    This produces an exact full-register unitary, up to numerical
    floating-point precision.
    """

    target_state = validate_target_state(target_state)

    dimension = target_state.size

    # Place the target state in the first column.
    matrix = np.eye(dimension, dtype=complex)
    matrix[:, 0] = target_state

    # QR decomposition produces an orthonormal basis.
    unitary, triangular = np.linalg.qr(matrix)

    # Fix the first column's global phase so that it equals
    # the requested target state.
    overlap = np.vdot(unitary[:, 0], target_state)

    if abs(overlap) > 0:
        unitary[:, 0] *= overlap / abs(overlap)

    if not np.allclose(
        unitary.conj().T @ unitary,
        np.eye(dimension),
        atol=1e-10
    ):
        raise RuntimeError("Failed to construct a unitary operator.")

    if not np.allclose(
        unitary[:, 0],
        target_state,
        atol=1e-10
    ):
        raise RuntimeError("Preparation unitary does not produce target state.")

    return unitary


def build_state_preparation_circuit(target_state):
    """
    Construct a circuit that prepares the target state from |0...0>.

    The preparation unitary is represented as one full-register
    multi-qubit gate.
    """

    target_state = validate_target_state(target_state)

    number_of_qubits = int(
        np.log2(target_state.size)
    )

    preparation_unitary = build_state_preparation_unitary(
        target_state
    )

    circuit = QuantumCircuit(number_of_qubits)

    if number_of_qubits == 1:
        circuit.add_single_qubit_gate(
            preparation_unitary,
            0
        )
    else:
        circuit.add_multi_qubit_gate(
            preparation_unitary,
            tuple(range(number_of_qubits))
        )

    return circuit


def simulate_state_preparation(target_state):
    """
    Simulate preparation of a target state.

    Returns the target state, prepared state, preparation circuit,
    preparation unitary and fidelity.
    """

    from .simulator import simulate_circuit

    target_state = validate_target_state(target_state)

    circuit = build_state_preparation_circuit(
        target_state
    )

    prepared_state = simulate_circuit(circuit)

    fidelity = float(
        abs(np.vdot(target_state, prepared_state)) ** 2
    )

    return {
        "target_state": target_state,
        "prepared_state": prepared_state,
        "circuit": circuit,
        "unitary": build_state_preparation_unitary(target_state),
        "fidelity": fidelity,
        "number_of_qubits": int(np.log2(target_state.size)),
    }


def sample_prepared_state(target_state, shots=1000, seed=None):
    """
    Sample computational-basis measurements of a prepared state.
    """

    if (
        not isinstance(shots, (int, np.integer))
        or isinstance(shots, (bool, np.bool_))
        or shots < 1
    ):
        raise ValueError("shots must be a positive integer.")

    result = simulate_state_preparation(target_state)

    probabilities = np.abs(result["prepared_state"]) ** 2

    rng = np.random.default_rng(seed)

    outcomes = rng.choice(
        len(probabilities),
        size=int(shots),
        p=probabilities
    )

    unique, frequencies = np.unique(
        outcomes,
        return_counts=True
    )

    counts = {
        int(outcome): int(frequency)
        for outcome, frequency in zip(unique, frequencies)
    }

    return {
        **result,
        "shots": int(shots),
        "counts": counts,
        "probabilities": probabilities,
        "outcomes": outcomes,
    }
