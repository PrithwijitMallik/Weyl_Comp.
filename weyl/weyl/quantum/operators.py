import numpy as np


def apply_operator(operator, state):
    """
    Apply a quantum operator to a state vector.
    """

    operator = np.asarray(operator, dtype=complex)
    state = np.asarray(state, dtype=complex)

    if operator.ndim != 2:
        raise ValueError("Operator must be a matrix.")

    if state.ndim != 1:
        raise ValueError("State must be a one-dimensional vector.")

    if operator.shape[1] != state.size:
        raise ValueError("Operator and state dimensions do not match.")

    if not np.all(np.isfinite(operator)):
        raise ValueError("Operator must contain finite values.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    return operator @ state


def is_hermitian(operator, tolerance=1e-10):
    """
    Check whether an operator is Hermitian.

    A Hermitian operator equals its conjugate transpose.
    """

    operator = np.asarray(operator, dtype=complex)

    if operator.ndim != 2:
        return False

    if operator.shape[0] != operator.shape[1]:
        return False

    if not np.all(np.isfinite(operator)):
        return False

    return np.allclose(
        operator,
        operator.conj().T,
        atol=tolerance
    )


def expectation_value(operator, state):
    """
    Calculate the expectation value <psi|A|psi>.
    """

    state = np.asarray(state, dtype=complex)

    if state.ndim != 1 or state.size == 0:
        raise ValueError("State must be a non-empty vector.")

    norm = np.linalg.norm(state)

    if not np.isclose(norm, 1.0, atol=1e-10):
        raise ValueError("State must be normalized.")

    result = apply_operator(operator, state)

    if operator.shape[0] != state.size:
        raise ValueError("Operator must be square and match the state.")

    return np.vdot(state, result)
