import numpy as np


IDENTITY = np.array([
    [1, 0],
    [0, 1]
], dtype=complex)


PAULI_X = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)


PAULI_Y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=complex)


PAULI_Z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)


HADAMARD = np.array([
    [1, 1],
    [1, -1]
], dtype=complex) / np.sqrt(2)


PHASE_S = np.array([
    [1, 0],
    [0, 1j]
], dtype=complex)


def is_unitary(operator, tolerance=1e-10):
    """
    Check whether a matrix is unitary.

    A unitary matrix satisfies U†U = I.
    """

    operator = np.asarray(operator, dtype=complex)

    if operator.ndim != 2:
        return False

    if operator.shape[0] != operator.shape[1]:
        return False

    if not np.all(np.isfinite(operator)):
        return False

    identity = np.eye(operator.shape[0])

    return np.allclose(
        operator.conj().T @ operator,
        identity,
        atol=tolerance
    )


def apply_gate(gate, state):
    """
    Apply a single-qubit gate to a state vector.
    """

    gate = np.asarray(gate, dtype=complex)
    state = np.asarray(state, dtype=complex)

    if gate.shape != (2, 2):
        raise ValueError("Single-qubit gate must be a 2x2 matrix.")

    if state.shape != (2,):
        raise ValueError("State must be a two-dimensional vector.")

    if not np.all(np.isfinite(gate)):
        raise ValueError("Gate must contain finite values.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    if not is_unitary(gate):
        raise ValueError("Quantum gate must be unitary.")

    return gate @ state