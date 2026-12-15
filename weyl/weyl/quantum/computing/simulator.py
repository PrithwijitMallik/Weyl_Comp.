import numpy as np

from .gates import is_unitary


def apply_single_qubit_gate(
    gate,
    state,
    target_qubit,
    number_of_qubits
):
    """Apply a single-qubit gate to any target qubit."""

    state = np.asarray(state, dtype=complex)

    if (
        not isinstance(number_of_qubits, int)
        or isinstance(number_of_qubits, bool)
        or number_of_qubits < 1
    ):
        raise ValueError("Number of qubits must be a positive integer.")

    if state.shape != (2 ** number_of_qubits,):
        raise ValueError("State dimension does not match qubit count.")

    if (
        not isinstance(target_qubit, int)
        or isinstance(target_qubit, bool)
        or not 0 <= target_qubit < number_of_qubits
    ):
        raise ValueError("Invalid target qubit.")

    gate = np.asarray(gate, dtype=complex)

    if gate.shape != (2, 2) or not is_unitary(gate):
        raise ValueError("Gate must be a valid 2x2 unitary matrix.")

    full_operator = np.array([[1]], dtype=complex)

    for qubit in range(number_of_qubits):
        factor = gate if qubit == target_qubit else np.eye(2)
        full_operator = np.kron(full_operator, factor)

    return full_operator @ state


def apply_multi_qubit_gate(
    gate,
    state,
    target_qubits,
    number_of_qubits
):
    """
    Apply a gate to an ordered collection of qubits.

    The first target qubit corresponds to the first gate subsystem.
    Qubit 0 is the most significant qubit.
    """

    state = np.asarray(state, dtype=complex)
    gate = np.asarray(gate, dtype=complex)

    if (
        not isinstance(number_of_qubits, int)
        or isinstance(number_of_qubits, bool)
        or number_of_qubits < 2
    ):
        raise ValueError("At least two circuit qubits are required.")

    if state.shape != (2 ** number_of_qubits,):
        raise ValueError("State dimension does not match qubit count.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    if not isinstance(target_qubits, (tuple, list)):
        raise ValueError("target_qubits must be a tuple or list.")

    if not 2 <= len(target_qubits) <= number_of_qubits:
        raise ValueError("Invalid number of target qubits.")

    for qubit in target_qubits:
        if (
            not isinstance(qubit, int)
            or isinstance(qubit, bool)
            or not 0 <= qubit < number_of_qubits
        ):
            raise ValueError("Invalid target qubit.")

    if len(set(target_qubits)) != len(target_qubits):
        raise ValueError("Target qubits must be distinct.")

    dimension = 2 ** len(target_qubits)

    if gate.shape != (dimension, dimension) or not is_unitary(gate):
        raise ValueError("Gate must be a matching unitary matrix.")

    tensor_state = state.reshape([2] * number_of_qubits)

    remaining = [
        qubit
        for qubit in range(number_of_qubits)
        if qubit not in target_qubits
    ]

    permutation = list(target_qubits) + remaining

    reordered = np.transpose(tensor_state, permutation)
    reordered = reordered.reshape(dimension, -1)

    transformed = gate @ reordered
    transformed = transformed.reshape([2] * number_of_qubits)

    inverse_permutation = np.argsort(permutation)

    restored = np.transpose(
        transformed,
        inverse_permutation
    )

    return restored.reshape(-1)


def apply_two_qubit_gate(
    gate,
    state,
    target_qubits,
    number_of_qubits
):
    """Apply a two-qubit gate to an ordered pair of distinct qubits."""

    if not isinstance(target_qubits, (tuple, list)):
        raise ValueError("Exactly two target qubits must be provided.")

    if len(target_qubits) != 2:
        raise ValueError("Exactly two target qubits must be provided.")

    return apply_multi_qubit_gate(
        gate,
        state,
        target_qubits,
        number_of_qubits
    )


def simulate_circuit(circuit, initial_state=None):
    """Execute all operations in a quantum circuit."""

    number_of_qubits = circuit.number_of_qubits

    if initial_state is None:
        state = np.zeros(2 ** number_of_qubits, dtype=complex)
        state[0] = 1.0
    else:
        state = np.asarray(initial_state, dtype=complex)

        if state.shape != (2 ** number_of_qubits,):
            raise ValueError("Initial state dimension is incorrect.")

        if not np.all(np.isfinite(state)):
            raise ValueError("Initial state must contain finite values.")

        if not np.isclose(np.linalg.norm(state), 1.0):
            raise ValueError("Initial state must be normalized.")

        state = state.copy()

    for operation in circuit.operations:
        operation_type = operation[0]

        if operation_type == "single":
            _, gate, target = operation

            state = apply_single_qubit_gate(
                gate,
                state,
                target,
                number_of_qubits
            )

        elif operation_type == "two":
            _, gate, targets = operation

            state = apply_two_qubit_gate(
                gate,
                state,
                targets,
                number_of_qubits
            )

        elif operation_type == "multi":
            _, gate, targets = operation

            state = apply_multi_qubit_gate(
                gate,
                state,
                targets,
                number_of_qubits
            )
        else:
            raise ValueError("Unknown circuit operation.")

    return state