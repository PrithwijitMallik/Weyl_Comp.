
"""
Quantum Noise Characterization and Mitigation
==============================================

Weyl's numerical tools for:
- Pauli noise channels
- Noise-channel characterization
- Pauli error-rate estimation
- Quantum-state fidelity
- Bloch-vector analysis
- Inverse Pauli noise-map mitigation
- Zero-noise extrapolation (ZNE)

Scope:
- Single-qubit density matrices
- Ideal numerical simulations
- No hardware integration

Important:
Inverse noise maps are generally not completely positive.
They may produce nonphysical density matrices. Such results
must be checked before being interpreted as quantum states.
"""

import numpy as np


IDENTITY = np.eye(2, dtype=complex)

PAULI_X = np.array(
    [[0, 1], [1, 0]],
    dtype=complex,
)

PAULI_Y = np.array(
    [[0, -1j], [1j, 0]],
    dtype=complex,
)

PAULI_Z = np.array(
    [[1, 0], [0, -1]],
    dtype=complex,
)


def _validate_probability(probability, name="probability"):
    if (
        isinstance(probability, (bool, np.bool_))
        or not np.isscalar(probability)
        or not np.isreal(probability)
        or not np.isfinite(probability)
        or probability < 0
        or probability > 1
    ):
        raise ValueError(
            f"{name} must be a finite real number between 0 and 1"
        )

    return float(probability)


def _validate_density_matrix(density_matrix, tolerance=1e-10):
    """Validate a physical single-qubit density matrix."""
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not np.isscalar(tolerance)
        or not np.isreal(tolerance)
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("tolerance must be a finite positive number")

    try:
        rho = np.asarray(density_matrix, dtype=complex)
    except (TypeError, ValueError) as exc:
        raise ValueError("Density matrix must be numerical") from exc

    if rho.shape != (2, 2):
        raise ValueError("Density matrix must have shape (2, 2)")

    if not np.all(np.isfinite(rho)):
        raise ValueError("Density matrix must contain finite values")

    if not np.allclose(rho, rho.conj().T, atol=tolerance):
        raise ValueError("Density matrix must be Hermitian")

    if not np.isclose(np.trace(rho), 1.0, atol=tolerance):
        raise ValueError("Density matrix must have unit trace")

    if np.min(np.linalg.eigvalsh(rho)) < -tolerance:
        raise ValueError("Density matrix must be positive semidefinite")

    return rho


def is_physical_density_matrix(density_matrix, tolerance=1e-10):
    """Return True if a matrix is a valid single-qubit density matrix."""
    try:
        _validate_density_matrix(density_matrix, tolerance)
        return True
    except (ValueError, TypeError):
        return False


def apply_pauli_noise(
    density_matrix,
    p_x=0.0,
    p_y=0.0,
    p_z=0.0,
):
    """
    Apply a Pauli channel.

    E(rho) = (1-p_x-p_y-p_z)rho
             + p_x X rho X
             + p_y Y rho Y
             + p_z Z rho Z

    The total probability of a non-identity error must not
    exceed one.
    """
    rho = _validate_density_matrix(density_matrix)

    p_x = _validate_probability(p_x, "p_x")
    p_y = _validate_probability(p_y, "p_y")
    p_z = _validate_probability(p_z, "p_z")

    total = p_x + p_y + p_z

    if total > 1.0 + 1e-12:
        raise ValueError("Total Pauli error probability cannot exceed 1")

    p_i = max(0.0, 1.0 - total)

    result = (
        p_i * rho
        + p_x * PAULI_X @ rho @ PAULI_X
        + p_y * PAULI_Y @ rho @ PAULI_Y
        + p_z * PAULI_Z @ rho @ PAULI_Z
    )

    return result


def apply_bit_flip_noise(density_matrix, probability):
    """Apply a bit-flip channel."""
    p = _validate_probability(probability)
    return apply_pauli_noise(density_matrix, p_x=p)


def apply_phase_flip_noise(density_matrix, probability):
    """Apply a phase-flip channel."""
    p = _validate_probability(probability)
    return apply_pauli_noise(density_matrix, p_z=p)


def apply_depolarizing_noise(density_matrix, probability):
    """
    Apply the depolarizing channel:

        E(rho) = (1-p)rho + p I/2

    Its Pauli error probabilities are p/4 for X, Y and Z.
    """
    p = _validate_probability(probability)

    return apply_pauli_noise(
        density_matrix,
        p_x=p / 4.0,
        p_y=p / 4.0,
        p_z=p / 4.0,
    )


def bloch_vector(density_matrix):
    """
    Calculate the Bloch vector (x, y, z).

    rho = 1/2 (I + xX + yY + zZ)
    """
    rho = _validate_density_matrix(density_matrix)

    x = float(np.real(np.trace(rho @ PAULI_X)))
    y = float(np.real(np.trace(rho @ PAULI_Y)))
    z = float(np.real(np.trace(rho @ PAULI_Z)))

    return np.array([x, y, z], dtype=float)


def density_matrix_from_bloch_vector(vector):
    """Construct a density matrix from a physical Bloch vector."""
    try:
        values = np.asarray(vector, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bloch vector must be numerical") from exc

    if values.shape != (3,):
        raise ValueError("Bloch vector must contain exactly three values")

    if not np.all(np.isfinite(values)):
        raise ValueError("Bloch vector must contain finite values")

    if np.linalg.norm(values) > 1.0 + 1e-10:
        raise ValueError("Bloch vector lies outside the physical Bloch sphere")

    rho = (
        IDENTITY
        + values[0] * PAULI_X
        + values[1] * PAULI_Y
        + values[2] * PAULI_Z
    ) / 2.0

    return rho


def state_fidelity(state_a, state_b):
    """
    Calculate Uhlmann fidelity between two density matrices.

    F(rho, sigma) =
        (Tr(sqrt(sqrt(rho) sigma sqrt(rho))))^2

    The returned fidelity lies between zero and one.
    """
    rho = _validate_density_matrix(state_a)
    sigma = _validate_density_matrix(state_b)

    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    sqrt_rho = (
        eigenvectors
        @ np.diag(np.sqrt(eigenvalues))
        @ eigenvectors.conj().T
    )

    middle = sqrt_rho @ sigma @ sqrt_rho
    middle = (middle + middle.conj().T) / 2.0

    middle_eigenvalues = np.linalg.eigvalsh(middle)
    middle_eigenvalues = np.clip(middle_eigenvalues, 0.0, None)

    fidelity = np.sum(np.sqrt(middle_eigenvalues)) ** 2

    return float(np.clip(np.real(fidelity), 0.0, 1.0))


def state_purity(density_matrix):
    """Calculate Tr(rho^2)."""
    rho = _validate_density_matrix(density_matrix)
    return float(np.real(np.trace(rho @ rho)))


def estimate_pauli_error_rates(chi_matrix, tolerance=1e-8):
    """
    Estimate Pauli error probabilities from a Pauli-basis chi matrix.

    Chi basis order: I, X, Y, Z.

    This assumes a Pauli channel, for which the chi matrix
    is diagonal in the Pauli basis.

    Returns a dictionary containing p_I, p_X, p_Y and p_Z.
    """
    try:
        chi = np.asarray(chi_matrix, dtype=complex)
    except (TypeError, ValueError) as exc:
        raise ValueError("Chi matrix must be numerical") from exc

    if chi.shape != (4, 4):
        raise ValueError("Chi matrix must have shape (4, 4)")

    if not np.all(np.isfinite(chi)):
        raise ValueError("Chi matrix must contain finite values")

    if not np.allclose(chi, chi.conj().T, atol=tolerance):
        raise ValueError("Chi matrix must be Hermitian")

    if np.min(np.linalg.eigvalsh(chi)) < -tolerance:
        raise ValueError("Chi matrix must be positive semidefinite")

    if np.max(np.abs(chi - np.diag(np.diag(chi)))) > tolerance:
        raise ValueError(
            "Chi matrix is not diagonal; this estimator requires a Pauli channel"
        )

    probabilities = np.real(np.diag(chi))

    if np.any(probabilities < -tolerance):
        raise ValueError("Pauli probabilities cannot be negative")

    probabilities = np.clip(probabilities, 0.0, None)

    if not np.isclose(np.sum(probabilities), 1.0, atol=tolerance):
        raise ValueError("Pauli probabilities must sum to one")

    probabilities /= np.sum(probabilities)

    return {
        "p_I": float(probabilities[0]),
        "p_X": float(probabilities[1]),
        "p_Y": float(probabilities[2]),
        "p_Z": float(probabilities[3]),
    }


def pauli_channel_from_error_rates(error_rates):
    """Create a Pauli-channel probability dictionary as a Kraus list."""
    if not hasattr(error_rates, "get"):
        raise ValueError("error_rates must be a mapping")

    p_x = _validate_probability(error_rates.get("p_X", 0.0), "p_X")
    p_y = _validate_probability(error_rates.get("p_Y", 0.0), "p_Y")
    p_z = _validate_probability(error_rates.get("p_Z", 0.0), "p_Z")

    total = p_x + p_y + p_z

    if total > 1.0 + 1e-12:
        raise ValueError("Pauli error probabilities cannot sum above one")

    p_i = max(0.0, 1.0 - total)

    return [
        np.sqrt(p_i) * IDENTITY,
        np.sqrt(p_x) * PAULI_X,
        np.sqrt(p_y) * PAULI_Y,
        np.sqrt(p_z) * PAULI_Z,
    ]


def scale_pauli_noise(
    p_x,
    p_y,
    p_z,
    scale_factor,
):
    """
    Scale Pauli error probabilities for noise-amplification studies.

    This is a probabilistic mixture model, not a universal
    physical implementation of circuit folding.

    The scaled probabilities must sum to at most one.
    """
    p_x = _validate_probability(p_x, "p_x")
    p_y = _validate_probability(p_y, "p_y")
    p_z = _validate_probability(p_z, "p_z")

    if (
        isinstance(scale_factor, (bool, np.bool_))
        or not np.isscalar(scale_factor)
        or not np.isreal(scale_factor)
        or not np.isfinite(scale_factor)
        or scale_factor < 0
    ):
        raise ValueError("scale_factor must be a finite nonnegative number")

    factor = float(scale_factor)

    scaled = np.array([p_x, p_y, p_z]) * factor

    if np.sum(scaled) > 1.0 + 1e-12:
        raise ValueError("Scaled error probabilities exceed one")

    return {
        "p_x": float(scaled[0]),
        "p_y": float(scaled[1]),
        "p_z": float(scaled[2]),
    }


def mitigate_pauli_noise(
    noisy_density_matrix,
    p_x=0.0,
    p_y=0.0,
    p_z=0.0,
    tolerance=1e-10,
):
    """
    Apply the algebraic inverse of a Pauli channel to a noisy state.

    This is a linear inverse map, not generally a physical quantum
    channel. It can amplify statistical noise and may produce a
    non-positive matrix.

    Returns:
        A dictionary containing:
        - mitigated_density_matrix
        - is_physical
        - original_bloch_vector
        - mitigated_bloch_vector
    """
    rho = _validate_density_matrix(noisy_density_matrix)

    p_x = _validate_probability(p_x, "p_x")
    p_y = _validate_probability(p_y, "p_y")
    p_z = _validate_probability(p_z, "p_z")

    if p_x + p_y + p_z > 1.0 + 1e-12:
        raise ValueError("Total Pauli error probability cannot exceed one")

    # A Pauli channel scales the Bloch components independently.
    lambda_x = 1.0 - 2.0 * (p_y + p_z)
    lambda_y = 1.0 - 2.0 * (p_x + p_z)
    lambda_z = 1.0 - 2.0 * (p_x + p_y)

    lambdas = np.array([lambda_x, lambda_y, lambda_z])

    if np.any(np.abs(lambdas) <= tolerance):
        raise ValueError(
            "Noise map is singular and cannot be inverted"
        )

    noisy_vector = bloch_vector(rho)
    corrected_vector = noisy_vector / lambdas

    corrected_matrix = (
        IDENTITY
        + corrected_vector[0] * PAULI_X
        + corrected_vector[1] * PAULI_Y
        + corrected_vector[2] * PAULI_Z
    ) / 2.0

    physical = is_physical_density_matrix(
        corrected_matrix,
        tolerance,
    )

    return {
        "mitigated_density_matrix": corrected_matrix,
        "is_physical": physical,
        "original_bloch_vector": noisy_vector,
        "mitigated_bloch_vector": corrected_vector,
    }


def zero_noise_extrapolation(
    noise_scales,
    expectation_values,
    polynomial_order=1,
):
    """
    Estimate the zero-noise expectation value by polynomial extrapolation.

    Fits:

        E(lambda) = a_0 + a_1 lambda + ... + a_n lambda^n

    The returned estimate is a_0.

    Noise scales must be distinct and nonnegative.
    polynomial_order must be smaller than the number of data points.
    """
    try:
        scales = np.asarray(noise_scales, dtype=float)
        values = np.asarray(expectation_values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Inputs must be numerical sequences") from exc

    if scales.ndim != 1 or values.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if len(scales) != len(values):
        raise ValueError("Noise scales and expectation values must have equal length")

    if len(scales) < 2:
        raise ValueError("At least two data points are required")

    if not np.all(np.isfinite(scales)) or not np.all(np.isfinite(values)):
        raise ValueError("Inputs must contain finite values")

    if np.any(scales < 0):
        raise ValueError("Noise scales cannot be negative")

    if len(np.unique(scales)) != len(scales):
        raise ValueError("Noise scales must be distinct")

    if (
        isinstance(polynomial_order, (bool, np.bool_))
        or not isinstance(polynomial_order, (int, np.integer))
        or polynomial_order < 1
        or polynomial_order >= len(scales)
    ):
        raise ValueError(
            "polynomial_order must be an integer between 1 and len(data)-1"
        )

    coefficients = np.polynomial.polynomial.polyfit(
        scales,
        values,
        int(polynomial_order),
    )

    return float(coefficients[0])


def zero_noise_extrapolation_analysis(
    noise_scales,
    expectation_values,
    polynomial_order=1,
):
    """
    Perform zero-noise extrapolation and return fit diagnostics.

    Returns the extrapolated value, polynomial coefficients,
    and residual sum of squares.
    """
    scales = np.asarray(noise_scales, dtype=float)
    values = np.asarray(expectation_values, dtype=float)

    estimate = zero_noise_extrapolation(
        scales,
        values,
        polynomial_order,
    )

    coefficients = np.polynomial.polynomial.polyfit(
        scales,
        values,
        int(polynomial_order),
    )

    fitted = np.polynomial.polynomial.polyval(
        scales,
        coefficients,
    )

    residual_sum_squares = float(
        np.sum((values - fitted) ** 2)
    )

    return {
        "zero_noise_estimate": estimate,
        "coefficients": coefficients,
        "fitted_values": fitted,
        "residual_sum_squares": residual_sum_squares,
    }


def compare_noise_fidelity(
    ideal_density_matrix,
    noisy_density_matrix,
    mitigated_density_matrix=None,
):
    """
    Compare state fidelity before and after noise mitigation.

    Returns ideal-to-noisy fidelity and, if supplied,
    ideal-to-mitigated fidelity.
    """
    ideal = _validate_density_matrix(ideal_density_matrix)
    noisy = _validate_density_matrix(noisy_density_matrix)

    result = {
        "noisy_fidelity": state_fidelity(ideal, noisy),
    }

    if mitigated_density_matrix is not None:
        mitigated = _validate_density_matrix(mitigated_density_matrix)
        result["mitigated_fidelity"] = state_fidelity(
            ideal,
            mitigated,
        )

    return result
