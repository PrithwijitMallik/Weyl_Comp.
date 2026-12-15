
import numpy as np


def _validate_tolerance(tolerance):
    """Validate a positive finite numerical tolerance."""
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float, np.integer, np.floating))
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Tolerance must be a positive finite number.")

    return float(tolerance)


def validate_observable(observable, tolerance=1e-10):
    """
    Check whether an observable is a finite, nonempty,
    square Hermitian matrix.
    """
    tolerance = _validate_tolerance(tolerance)

    try:
        observable = np.asarray(observable, dtype=complex)
    except (TypeError, ValueError):
        return False

    if observable.ndim != 2:
        return False

    if observable.shape[0] == 0:
        return False

    if observable.shape[0] != observable.shape[1]:
        return False

    if not np.all(np.isfinite(observable)):
        return False

    return np.allclose(
        observable,
        observable.conj().T,
        atol=tolerance,
        rtol=0
    )


def _validate_state(state, dimension, tolerance):
    """Validate and normalize a pure state vector."""
    try:
        state = np.asarray(state, dtype=complex)
    except (TypeError, ValueError) as exc:
        raise ValueError("State must be a numeric vector.") from exc

    if state.ndim != 1 or state.size != dimension:
        raise ValueError("State dimension must match the observable.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    norm = np.linalg.norm(state)

    if norm <= tolerance:
        raise ValueError("State cannot be the zero vector.")

    return state / norm


def _validate_density_matrix(state, dimension, tolerance):
    """Validate a density matrix using physical-state conditions."""
    try:
        from .density_matrices import validate_density_matrix
    except ImportError as exc:
        raise ImportError(
            "Density-matrix validation is unavailable."
        ) from exc

    try:
        state = np.asarray(state, dtype=complex)
    except (TypeError, ValueError) as exc:
        raise ValueError("Density matrix must be numeric.") from exc

    if state.shape != (dimension, dimension):
        raise ValueError("Density matrix dimension must match the observable.")

    if not validate_density_matrix(state, tolerance):
        raise ValueError("Input is not a valid density matrix.")

    return state


def observable_eigensystem(observable, tolerance=1e-10):
    """
    Return distinct eigenvalues and their eigenspace projectors.

    Degenerate eigenvalues are grouped into a single outcome.

    Returns
    -------
    tuple
        (eigenvalues, projectors)
        Eigenvalues is a one-dimensional array.
        Projectors is a list of square matrices.
    """
    tolerance = _validate_tolerance(tolerance)

    if not validate_observable(observable, tolerance):
        raise ValueError("Observable must be a valid Hermitian matrix.")

    observable = np.asarray(observable, dtype=complex)

    eigenvalues, eigenvectors = np.linalg.eigh(observable)

    distinct_values = []
    projectors = []

    start = 0

    while start < len(eigenvalues):
        end = start + 1

        while (
            end < len(eigenvalues)
            and abs(eigenvalues[end] - eigenvalues[start]) <= tolerance
        ):
            end += 1

        eigenspace = eigenvectors[:, start:end]

        projector = eigenspace @ eigenspace.conj().T

        distinct_values.append(float(np.mean(eigenvalues[start:end])))
        projectors.append(projector)

        start = end

    return np.asarray(distinct_values), projectors


def measurement_probabilities(state, observable, tolerance=1e-10):
    """
    Calculate measurement probabilities for a Hermitian observable.

    Supports:
    - Pure-state vectors.
    - Density matrices.

    Returns probabilities in the same order as the distinct
    eigenvalues returned by observable_eigensystem.
    """
    tolerance = _validate_tolerance(tolerance)

    if not validate_observable(observable, tolerance):
        raise ValueError("Observable must be a valid Hermitian matrix.")

    observable = np.asarray(observable, dtype=complex)
    dimension = observable.shape[0]

    eigenvalues, projectors = observable_eigensystem(
        observable, tolerance
    )

    state_array = np.asarray(state)

    if state_array.ndim == 1:
        normalized_state = _validate_state(
            state, dimension, tolerance
        )

        probabilities = np.array([
            np.vdot(
                normalized_state,
                projector @ normalized_state
            ).real
            for projector in projectors
        ])

    elif state_array.ndim == 2:
        density_matrix = _validate_density_matrix(
            state, dimension, tolerance
        )

        probabilities = np.array([
            np.trace(projector @ density_matrix).real
            for projector in projectors
        ])

    else:
        raise ValueError(
            "State must be a vector or a density matrix."
        )

    probabilities = np.clip(probabilities, 0.0, 1.0)

    total = np.sum(probabilities)

    if total <= tolerance:
        raise ValueError("Measurement probabilities are invalid.")

    probabilities /= total

    return probabilities


def post_measurement_state(
    state,
    observable,
    outcome,
    tolerance=1e-10
):
    """
    Calculate the post-measurement state for a specified eigenvalue.

    Uses the projective (Lüders) measurement update rule.

    For pure states:
        |psi'> = P|psi> / sqrt(p)

    For density matrices:
        rho' = P rho P / p
    """
    tolerance = _validate_tolerance(tolerance)

    if not validate_observable(observable, tolerance):
        raise ValueError("Observable must be a valid Hermitian matrix.")

    observable = np.asarray(observable, dtype=complex)
    dimension = observable.shape[0]

    eigenvalues, projectors = observable_eigensystem(
        observable, tolerance
    )

    if (
        isinstance(outcome, bool)
        or not isinstance(outcome, (int, float, np.integer, np.floating))
        or not np.isfinite(outcome)
    ):
        raise ValueError("Outcome must be a finite numeric eigenvalue.")

    matches = np.where(
        np.isclose(eigenvalues, outcome, atol=tolerance, rtol=0)
    )[0]

    if len(matches) != 1:
        raise ValueError("Outcome is not an eigenvalue of the observable.")

    projector = projectors[matches[0]]

    state_array = np.asarray(state)

    if state_array.ndim == 1:
        normalized_state = _validate_state(
            state, dimension, tolerance
        )

        projected_state = projector @ normalized_state

        probability = np.vdot(
            projected_state, projected_state
        ).real

        if probability <= tolerance:
            raise ValueError("The selected outcome has zero probability.")

        return projected_state / np.sqrt(probability)

    elif state_array.ndim == 2:
        density_matrix = _validate_density_matrix(
            state, dimension, tolerance
        )

        projected_state = (
            projector @ density_matrix @ projector
        )

        probability = np.trace(projected_state).real

        if probability <= tolerance:
            raise ValueError("The selected outcome has zero probability.")

        return projected_state / probability

    raise ValueError("State must be a vector or a density matrix.")


def measure_observable(
    state,
    observable,
    shots=1,
    rng=None,
    tolerance=1e-10
):
    """
    Sample measurement outcomes of a Hermitian observable.

    Parameters
    ----------
    state : array_like
        Pure-state vector or density matrix.
    observable : array_like
        Hermitian observable.
    shots : int
        Number of independent measurements.
    rng : numpy.random.Generator, optional
        Random-number generator for reproducible experiments.
    tolerance : float
        Numerical tolerance.

    Returns
    -------
    numpy.ndarray
        Sampled observable eigenvalues.
    """
    if (
        isinstance(shots, bool)
        or not isinstance(shots, (int, np.integer))
        or shots <= 0
    ):
        raise ValueError("Shots must be a positive integer.")

    if rng is None:
        rng = np.random.default_rng()

    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a NumPy Generator.")

    eigenvalues, _ = observable_eigensystem(
        observable, tolerance
    )

    probabilities = measurement_probabilities(
        state, observable, tolerance
    )

    indices = rng.choice(
        len(eigenvalues),
        size=int(shots),
        p=probabilities
    )

    return eigenvalues[indices]
