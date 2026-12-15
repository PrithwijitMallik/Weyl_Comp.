
import numpy as np


def _validate_tolerance(tolerance):
    """Validate a numerical comparison tolerance."""
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float, np.integer, np.floating))
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Tolerance must be a positive finite number.")

    return float(tolerance)


def density_matrix_from_state(state):
    """
    Construct a density matrix from a normalized pure state.

    rho = |psi><psi|

    Parameters
    ----------
    state : array_like
        One-dimensional normalized complex state vector.

    Returns
    -------
    numpy.ndarray
        The density matrix.
    """
    state = np.asarray(state, dtype=complex)

    if state.ndim != 1 or state.size == 0:
        raise ValueError("State must be a nonempty one-dimensional vector.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    if not np.isclose(np.linalg.norm(state), 1.0, atol=1e-10, rtol=0):
        raise ValueError("State must be normalized.")

    return np.outer(state, state.conj())


def density_matrix_from_ensemble(states, probabilities):
    """
    Construct a density matrix from a statistical ensemble.

    rho = sum_i p_i |psi_i><psi_i|

    Each state must be normalized and have the same dimension.
    Probabilities must be nonnegative and sum to one.
    """
    try:
        states = list(states)
    except TypeError as exc:
        raise ValueError("States must be an iterable of state vectors.") from exc

    probabilities = np.asarray(probabilities, dtype=float)

    if not states:
        raise ValueError("At least one state is required.")

    if probabilities.ndim != 1:
        raise ValueError("Probabilities must be one-dimensional.")

    if len(states) != probabilities.size:
        raise ValueError("Each state must have one corresponding probability.")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities must be finite.")

    if np.any(probabilities < 0):
        raise ValueError("Probabilities cannot be negative.")

    if not np.isclose(np.sum(probabilities), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Probabilities must sum to one.")

    state_vectors = []

    dimension = None

    for state in states:
        state = np.asarray(state, dtype=complex)

        if state.ndim != 1 or state.size == 0:
            raise ValueError("Every state must be a nonempty vector.")

        if not np.all(np.isfinite(state)):
            raise ValueError("States must contain finite values.")

        if not np.isclose(
            np.linalg.norm(state), 1.0, atol=1e-10, rtol=0
        ):
            raise ValueError("Every state must be normalized.")

        if dimension is None:
            dimension = state.size
        elif state.size != dimension:
            raise ValueError("All states must have the same dimension.")

        state_vectors.append(state)

    density_matrix = np.zeros(
        (dimension, dimension),
        dtype=complex
    )

    for probability, state in zip(probabilities, state_vectors):
        density_matrix += probability * np.outer(state, state.conj())

    return density_matrix


def validate_density_matrix(density_matrix, tolerance=1e-10):
    """
    Check whether a matrix is a physically valid density matrix.

    A valid density matrix must be:

    1. Square and nonempty.
    2. Finite.
    3. Hermitian.
    4. Unit trace.
    5. Positive semidefinite.
    """
    tolerance = _validate_tolerance(tolerance)

    try:
        density_matrix = np.asarray(density_matrix, dtype=complex)
    except (TypeError, ValueError):
        return False

    if density_matrix.ndim != 2:
        return False

    if density_matrix.shape[0] == 0:
        return False

    if density_matrix.shape[0] != density_matrix.shape[1]:
        return False

    if not np.all(np.isfinite(density_matrix)):
        return False

    if not np.allclose(
        density_matrix,
        density_matrix.conj().T,
        atol=tolerance,
        rtol=0
    ):
        return False

    trace = np.trace(density_matrix)

    if not np.isclose(trace.imag, 0.0, atol=tolerance, rtol=0):
        return False

    if not np.isclose(trace.real, 1.0, atol=tolerance, rtol=0):
        return False

    eigenvalues = np.linalg.eigvalsh(
        (density_matrix + density_matrix.conj().T) / 2
    )

    if np.any(eigenvalues < -tolerance):
        return False

    return True


def density_matrix_eigenvalues(density_matrix, tolerance=1e-10):
    """
    Return the eigenvalues of a valid density matrix.

    Eigenvalues represent the probabilities associated with
    the spectral decomposition of the density operator.
    """
    if not validate_density_matrix(density_matrix, tolerance):
        raise ValueError("Input is not a valid density matrix.")

    density_matrix = np.asarray(density_matrix, dtype=complex)

    return np.linalg.eigvalsh(density_matrix)


def calculate_purity(density_matrix, tolerance=1e-10):
    """
    Calculate quantum-state purity.

    Purity = Tr(rho^2)

    Pure state:  purity = 1
    Mixed state: purity < 1
    """
    if not validate_density_matrix(density_matrix, tolerance):
        raise ValueError("Input is not a valid density matrix.")

    density_matrix = np.asarray(density_matrix, dtype=complex)

    purity = np.trace(density_matrix @ density_matrix)

    return float(purity.real)


def is_pure_density_matrix(density_matrix, tolerance=1e-10):
    """
    Determine whether a valid density matrix represents a pure state.

    A density matrix is pure if Tr(rho^2) = 1.
    """
    tolerance = _validate_tolerance(tolerance)

    if not validate_density_matrix(density_matrix, tolerance):
        return False

    purity = calculate_purity(density_matrix, tolerance)

    return np.isclose(purity, 1.0, atol=tolerance, rtol=0)


def is_mixed_density_matrix(density_matrix, tolerance=1e-10):
    """
    Determine whether a valid density matrix represents a mixed state.

    A mixed state has Tr(rho^2) < 1.
    """
    tolerance = _validate_tolerance(tolerance)

    if not validate_density_matrix(density_matrix, tolerance):
        return False

    purity = calculate_purity(density_matrix, tolerance)

    return purity < 1.0 - tolerance
