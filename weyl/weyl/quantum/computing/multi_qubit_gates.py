import numpy as np

from weyl.quantum.computing.gates import is_unitary


CNOT = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0]
], dtype=complex)


CONTROLLED_Z = np.diag([
    1, 1, 1, -1
]).astype(complex)


SWAP = np.array([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1]
], dtype=complex)


def apply_two_qubit_gate(gate, state):
    """
    Apply a two-qubit unitary gate to a four-dimensional state.
    """

    gate = np.asarray(gate, dtype=complex)
    state = np.asarray(state, dtype=complex)

    if gate.shape != (4, 4):
        raise ValueError("Two-qubit gate must be a 4x4 matrix.")

    if state.shape != (4,):
        raise ValueError("Two-qubit state must have four amplitudes.")

    if not np.all(np.isfinite(gate)):
        raise ValueError("Gate must contain finite values.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    if not is_unitary(gate):
        raise ValueError("Gate must be unitary.")

    return gate @ state
