import numpy as np


def tensor_product(state_a, state_b):
    """
    Calculate the tensor product of two quantum state vectors.
    """

    state_a = np.asarray(state_a, dtype=complex)
    state_b = np.asarray(state_b, dtype=complex)

    if state_a.ndim != 1 or state_b.ndim != 1:
        raise ValueError("Both states must be one-dimensional vectors.")

    if state_a.size == 0 or state_b.size == 0:
        raise ValueError("States cannot be empty.")

    if not np.all(np.isfinite(state_a)):
        raise ValueError("First state must contain finite values.")

    if not np.all(np.isfinite(state_b)):
        raise ValueError("Second state must contain finite values.")

    return np.kron(state_a, state_b)


def bell_state(state="phi_plus"):
    """
    Construct one of the four Bell states.

    Supported states:
    phi_plus, phi_minus, psi_plus, psi_minus
    """

    bell_states = {
        "phi_plus": np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2),

        "phi_minus": np.array([1, 0, 0, -1], dtype=complex) / np.sqrt(2),

        "psi_plus": np.array([0, 1, 1, 0], dtype=complex) / np.sqrt(2),

        "psi_minus": np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2),
    }

    if state not in bell_states:
        raise ValueError("Unknown Bell state.")

    return bell_states[state].copy()


def is_separable_two_qubit_state(state, tolerance=1e-10):
    """
    Check whether a pure two-qubit state is separable.

    A two-qubit pure state is separable if its 2x2
    coefficient matrix has rank one.
    """

    state = np.asarray(state, dtype=complex)

    if state.shape != (4,):
        raise ValueError("State must be a four-dimensional vector.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    norm = np.linalg.norm(state)

    if not np.isclose(norm, 1.0, atol=tolerance):
        raise ValueError("State must be normalized.")

    coefficient_matrix = state.reshape(2, 2)

    determinant = np.linalg.det(coefficient_matrix)

    return np.isclose(determinant, 0.0, atol=tolerance)
