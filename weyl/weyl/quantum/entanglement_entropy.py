
"""Entanglement entropy and purity tools for quantum density matrices."""

import numpy as np

from .density_matrices import validate_density_matrix
from .partial_trace import partial_trace_all_but


def _validate_tolerance(tolerance):
    """Ensure numerical tolerance is positive and finite."""
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not isinstance(tolerance, (int, float, np.integer, np.floating))
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("tolerance must be a positive finite number.")


def _validated_density_matrix(density_matrix, tolerance):
    """Validate and return a complex density matrix."""
    _validate_tolerance(tolerance)

    rho = np.asarray(density_matrix, dtype=complex)

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError("Density matrix must be a square matrix.")

    if not np.all(np.isfinite(rho)):
        raise ValueError("Density matrix must contain finite values.")

    if validate_density_matrix(rho, tolerance=tolerance) is False:
        raise ValueError("Input is not a valid density matrix.")

    return rho


def von_neumann_entropy(density_matrix, tolerance=1e-10):
    """
    Calculate the von Neumann entropy in bits.

    S(rho) = -Tr(rho log2(rho))

    Zero eigenvalues contribute zero by convention.
    """
    rho = _validated_density_matrix(density_matrix, tolerance)

    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = np.real(eigenvalues)

    # Remove tiny numerical deviations around zero.
    eigenvalues[np.abs(eigenvalues) < tolerance] = 0.0

    if np.any(eigenvalues < 0):
        raise ValueError("Density matrix has negative eigenvalues.")

    positive = eigenvalues[eigenvalues > 0]

    entropy = -np.sum(positive * np.log2(positive))

    # Suppress negligible floating-point noise.
    if abs(entropy) < tolerance:
        return 0.0

    return float(entropy)


def reduced_state_entropy(
    density_matrix,
    subsystem_dimensions,
    keep,
    tolerance=1e-10,
):
    """
    Calculate the entropy of a reduced state.

    Parameters
    ----------
    density_matrix : array_like
        Full system density matrix.
    subsystem_dimensions : iterable of int
        Dimensions of the tensor-product subsystems.
    keep : iterable of int
        Zero-based subsystem indices to retain.
    tolerance : float
        Numerical tolerance.

    Returns
    -------
    float
        Von Neumann entropy of the reduced density matrix, in bits.
    """
    rho = _validated_density_matrix(density_matrix, tolerance)

    reduced = partial_trace_all_but(
        rho,
        subsystem_dimensions,
        keep,
        tolerance=tolerance,
    )

    return von_neumann_entropy(reduced, tolerance=tolerance)


def bipartite_entanglement_entropy(
    density_matrix,
    subsystem_dimensions,
    subsystem=0,
    tolerance=1e-10,
):
    """
    Calculate bipartite entanglement entropy for a pure state.

    The global state must be pure and have exactly two subsystems.
    The entropy is calculated from the reduced state of the selected
    subsystem. For pure bipartite states, either subsystem gives
    the same entropy.
    """
    rho = _validated_density_matrix(density_matrix, tolerance)

    try:
        dimensions = tuple(subsystem_dimensions)
    except TypeError as exc:
        raise ValueError(
            "subsystem_dimensions must be an iterable of two dimensions."
        ) from exc

    if len(dimensions) != 2:
        raise ValueError(
            "Bipartite entanglement entropy requires exactly two subsystems."
        )

    if (
        isinstance(subsystem, (bool, np.bool_))
        or not isinstance(subsystem, (int, np.integer))
        or subsystem not in (0, 1)
    ):
        raise ValueError("subsystem must be 0 or 1.")

    purity = float(np.real(np.trace(rho @ rho)))

    if abs(purity - 1.0) > tolerance:
        raise ValueError(
            "Bipartite entanglement entropy requires a pure global state."
        )

    return reduced_state_entropy(
        rho,
        dimensions,
        keep=[subsystem],
        tolerance=tolerance,
    )


def reduced_state_purity(
    density_matrix,
    subsystem_dimensions,
    keep,
    tolerance=1e-10,
):
    """Calculate Tr(rho_reduced squared) for selected subsystems."""
    rho = _validated_density_matrix(density_matrix, tolerance)

    reduced = partial_trace_all_but(
        rho,
        subsystem_dimensions,
        keep,
        tolerance=tolerance,
    )

    purity = np.real(np.trace(reduced @ reduced))

    return float(purity)


def linear_entropy(density_matrix, tolerance=1e-10):
    """
    Calculate linear entropy: 1 - Tr(rho squared).

    Linear entropy is zero for pure states and increases as
    the state becomes mixed. It is not the von Neumann entropy.
    """
    rho = _validated_density_matrix(density_matrix, tolerance)

    purity = float(np.real(np.trace(rho @ rho)))
    entropy = 1.0 - purity

    if abs(entropy) < tolerance:
        return 0.0

    return float(entropy)


def is_entangled_pure_state(
    density_matrix,
    subsystem_dimensions,
    subsystem=0,
    tolerance=1e-10,
):
    """
    Determine whether a pure bipartite state is entangled.

    For a pure bipartite global state, the state is entangled exactly
    when either reduced subsystem is mixed.
    """
    rho = _validated_density_matrix(density_matrix, tolerance)

    try:
        dimensions = tuple(subsystem_dimensions)
    except TypeError as exc:
        raise ValueError(
            "subsystem_dimensions must contain two dimensions."
        ) from exc

    if len(dimensions) != 2:
        raise ValueError("Exactly two subsystem dimensions are required.")

    if (
        isinstance(subsystem, (bool, np.bool_))
        or not isinstance(subsystem, (int, np.integer))
        or subsystem not in (0, 1)
    ):
        raise ValueError("subsystem must be 0 or 1.")

    global_purity = float(np.real(np.trace(rho @ rho)))

    if abs(global_purity - 1.0) > tolerance:
        raise ValueError("The global density matrix must represent a pure state.")

    local_purity = reduced_state_purity(
        rho,
        dimensions,
        keep=[subsystem],
        tolerance=tolerance,
    )

    return bool(local_purity < 1.0 - tolerance)
