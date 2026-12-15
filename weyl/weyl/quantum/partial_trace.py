
"""Partial trace operations for composite quantum systems."""

import math

import numpy as np

from .density_matrices import validate_density_matrix


def _validate_subsystem_dimensions(subsystem_dimensions):
    """Validate and return subsystem dimensions."""
    try:
        dimensions = tuple(subsystem_dimensions)
    except TypeError as exc:
        raise ValueError("Subsystem dimensions must be an iterable.") from exc

    if not dimensions:
        raise ValueError("At least one subsystem is required.")

    if any(
        isinstance(d, (bool, np.bool_))
        or not isinstance(d, (int, np.integer))
        or d <= 0
        for d in dimensions
    ):
        raise ValueError(
            "Every subsystem dimension must be a positive integer."
        )

    return tuple(int(d) for d in dimensions)


def _validate_subsystems(subsystems, number_of_subsystems):
    """Validate subsystem indices and return a sorted tuple."""
    try:
        selected = tuple(subsystems)
    except TypeError as exc:
        raise ValueError("Subsystem indices must be iterable.") from exc

    if not selected:
        raise ValueError("At least one subsystem must be selected.")

    if any(
        isinstance(index, (bool, np.bool_))
        or not isinstance(index, (int, np.integer))
        for index in selected
    ):
        raise ValueError("Subsystem indices must be integers.")

    selected = tuple(int(index) for index in selected)

    if len(set(selected)) != len(selected):
        raise ValueError("Subsystem indices must not contain duplicates.")

    if any(
        index < 0 or index >= number_of_subsystems
        for index in selected
    ):
        raise ValueError("Subsystem index is out of range.")

    return tuple(sorted(selected))


def partial_trace(
    density_matrix,
    subsystem_dimensions,
    trace_out,
    tolerance=1e-10,
):
    """
    Trace out selected subsystems from a composite density matrix.

    Parameters
    ----------
    density_matrix : array_like
        Composite density matrix.
    subsystem_dimensions : iterable of int
        Dimensions of the subsystems in their tensor-product order.
    trace_out : iterable of int
        Zero-based subsystem indices to eliminate.
    tolerance : float
        Numerical tolerance.

    Returns
    -------
    numpy.ndarray
        Reduced density matrix of the remaining subsystems.

    Notes
    -----
    The basis ordering follows NumPy's standard Kronecker-product
    convention: the first subsystem is the leftmost tensor factor.
    """
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not isinstance(tolerance, (int, float, np.integer, np.floating))
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Tolerance must be a positive finite number.")

    tolerance = float(tolerance)
    dimensions = _validate_subsystem_dimensions(subsystem_dimensions)

    matrix = np.asarray(density_matrix, dtype=complex)

    total_dimension = math.prod(dimensions)

    if matrix.shape != (total_dimension, total_dimension):
        raise ValueError(
            "Density matrix shape does not match subsystem dimensions."
        )

    if not validate_density_matrix(matrix, tolerance=tolerance):
        raise ValueError("Input must be a valid density matrix.")

    traced = _validate_subsystems(trace_out, len(dimensions))

    remaining = tuple(
        index
        for index in range(len(dimensions))
        if index not in traced
    )

    if not remaining:
        raise ValueError(
            "Cannot trace out every subsystem; at least one must remain."
        )

    tensor = matrix.reshape(dimensions + dimensions)

    number_of_subsystems = len(dimensions)

    # Bring retained row indices, traced row indices,
    # retained column indices, traced column indices together.
    permutation = (
        list(remaining)
        + list(traced)
        + [number_of_subsystems + i for i in remaining]
        + [number_of_subsystems + i for i in traced]
    )

    tensor = np.transpose(tensor, permutation)

    retained_dimension = math.prod(
        dimensions[index] for index in remaining
    )

    traced_dimension = math.prod(
        dimensions[index] for index in traced
    )

    tensor = tensor.reshape(
        retained_dimension,
        traced_dimension,
        retained_dimension,
        traced_dimension,
    )

    reduced = np.einsum("aibi->ab", tensor)

    # Remove negligible numerical asymmetry.
    reduced = (reduced + reduced.conj().T) / 2

    return reduced


def partial_trace_all_but(
    density_matrix,
    subsystem_dimensions,
    keep,
    tolerance=1e-10,
):
    """
    Retain selected subsystems and trace out all others.

    Parameters
    ----------
    density_matrix : array_like
        Composite density matrix.
    subsystem_dimensions : iterable of int
        Dimensions of the component subsystems.
    keep : iterable of int
        Zero-based indices of subsystems to retain.
    tolerance : float
        Numerical tolerance.

    Returns
    -------
    numpy.ndarray
        Reduced density matrix of the retained subsystems.
    """
    dimensions = _validate_subsystem_dimensions(subsystem_dimensions)

    retained = _validate_subsystems(keep, len(dimensions))

    traced = tuple(
        index
        for index in range(len(dimensions))
        if index not in retained
    )

    if not traced:
        matrix = np.asarray(density_matrix, dtype=complex)

        total_dimension = math.prod(dimensions)

        if matrix.shape != (total_dimension, total_dimension):
            raise ValueError(
                "Density matrix shape does not match subsystem dimensions."
            )

        if not validate_density_matrix(matrix, tolerance=tolerance):
            raise ValueError("Input must be a valid density matrix.")

        return matrix.copy()

    return partial_trace(
        density_matrix,
        dimensions,
        traced,
        tolerance=tolerance,
    )


def reduced_density_matrix(
    density_matrix,
    subsystem_dimensions,
    subsystem,
    tolerance=1e-10,
):
    """
    Obtain the reduced density matrix of one subsystem.

    Parameters
    ----------
    density_matrix : array_like
        Composite density matrix.
    subsystem_dimensions : iterable of int
        Dimensions of all subsystems.
    subsystem : int
        Zero-based index of the subsystem to retain.
    tolerance : float
        Numerical tolerance.

    Returns
    -------
    numpy.ndarray
        Reduced density matrix of the selected subsystem.
    """
    return partial_trace_all_but(
        density_matrix,
        subsystem_dimensions,
        keep=(subsystem,),
        tolerance=tolerance,
    )
