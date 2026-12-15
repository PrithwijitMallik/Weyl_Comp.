import numpy as np
def normalize_state(state):
    """
    Normalize a quantum state vector.

    A normalized quantum state has total probability equal to 1.
    """

    state = np.asarray(state, dtype=complex)

    if state.ndim != 1:
        raise ValueError("Quantum state must be a one-dimensional vector.")

    if state.size == 0:
        raise ValueError("Quantum state cannot be empty.")

    if not np.all(np.isfinite(state)):
        raise ValueError("Quantum state must contain finite values.")

    norm = np.linalg.norm(state)

    if norm == 0:
        raise ValueError("Cannot normalize a zero state.")

    return state / norm


def is_normalized(state, tolerance=1e-10):
    """
    Check whether a quantum state has unit norm.
    """

    state = np.asarray(state, dtype=complex)

    if state.ndim != 1 or state.size == 0:
        return False

    if not np.all(np.isfinite(state)):
        return False

    return np.isclose(np.linalg.norm(state), 1.0, atol=tolerance)


def basis_state(number_of_states, index):
    """
    Construct a computational basis state.

    Example:
    basis_state(2, 0) returns |0> = [1, 0].
    basis_state(2, 1) returns |1> = [0, 1].
    """

    if not isinstance(number_of_states, int) or number_of_states < 1:
        raise ValueError("Number of states must be a positive integer.")

    if not isinstance(index, int) or not 0 <= index < number_of_states:
        raise ValueError("Basis-state index is out of range.")

    state = np.zeros(number_of_states, dtype=complex)
    state[index] = 1.0

    return state