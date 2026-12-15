
"""
Quantum Process Tomography
==========================

Single-qubit quantum process characterization using:
- Kraus operators
- Choi matrices
- Pauli-basis chi matrices
- Process reconstruction
- Process fidelity
- Average gate fidelity

Convention:
- Choi vectorization is column-major (Fortran ordering).
- Choi subsystem ordering is input tensor output.
- Pauli basis ordering is I, X, Y, Z.
"""

import numpy as np


IDENTITY = np.eye(2, dtype=complex)

PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)

PAULI_BASIS = (IDENTITY, PAULI_X, PAULI_Y, PAULI_Z)
BASIS_LABELS = ("I", "X", "Y", "Z")


def _validate_tolerance(tolerance):
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not np.isscalar(tolerance)
        or not np.isreal(tolerance)
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("tolerance must be a finite positive number")
    return float(tolerance)


def _validate_matrix(matrix, name="matrix"):
    try:
        result = np.asarray(matrix, dtype=complex)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numerical matrix") from exc

    if result.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values")

    return result


def _validate_qubit_operator(operator, name="operator"):
    result = _validate_matrix(operator, name)

    if result.shape != (2, 2):
        raise ValueError(f"{name} must have shape (2, 2)")

    return result


def _validate_density_matrix(density_matrix, tolerance=1e-10):
    tolerance = _validate_tolerance(tolerance)
    rho = _validate_qubit_operator(density_matrix, "density_matrix")

    if not np.allclose(rho, rho.conj().T, atol=tolerance):
        raise ValueError("Density matrix must be Hermitian")

    if not np.isclose(np.trace(rho), 1.0, atol=tolerance):
        raise ValueError("Density matrix must have unit trace")

    if np.min(np.linalg.eigvalsh(rho)) < -tolerance:
        raise ValueError("Density matrix must be positive semidefinite")

    return rho


def _validate_kraus_operators(kraus_operators):
    if isinstance(kraus_operators, np.ndarray):
        if kraus_operators.ndim == 2:
            operators = [kraus_operators]
        elif kraus_operators.ndim == 3:
            operators = list(kraus_operators)
        else:
            raise ValueError("Invalid Kraus operator array")
    else:
        try:
            operators = list(kraus_operators)
        except TypeError as exc:
            raise ValueError("Kraus operators must be iterable") from exc

    if not operators:
        raise ValueError("At least one Kraus operator is required")

    return [
        _validate_qubit_operator(operator, f"Kraus operator {index}")
        for index, operator in enumerate(operators)
    ]


def validate_kraus_channel(kraus_operators, tolerance=1e-10):
    """Check the trace-preserving Kraus completeness relation."""
    tolerance = _validate_tolerance(tolerance)
    operators = _validate_kraus_operators(kraus_operators)

    completeness = sum(
        (k.conj().T @ k for k in operators),
        np.zeros((2, 2), dtype=complex),
    )

    if not np.allclose(completeness, IDENTITY, atol=tolerance):
        raise ValueError("Kraus operators do not define a trace-preserving channel")

    return True


def validate_quantum_channel(kraus_operators, tolerance=1e-10):
    """Alias for validate_kraus_channel."""
    return validate_kraus_channel(kraus_operators, tolerance)


def apply_quantum_channel(density_matrix, kraus_operators):
    """Apply E(rho) = sum_k K_k rho K_k dagger."""
    rho = _validate_density_matrix(density_matrix)
    operators = _validate_kraus_operators(kraus_operators)
    validate_kraus_channel(operators)

    return sum(
        (k @ rho @ k.conj().T for k in operators),
        np.zeros((2, 2), dtype=complex),
    )


def create_choi_matrix(kraus_operators):
    """
    Construct the unnormalized Choi matrix.

    J = sum_k |K_k>><<K_k|

    Vectorization is column-major. The tensor ordering is
    input tensor output, so the trace-preserving condition is
    Tr_output(J) = I_input.
    """
    operators = _validate_kraus_operators(kraus_operators)
    validate_kraus_channel(operators)

    choi = np.zeros((4, 4), dtype=complex)

    for operator in operators:
        vector = operator.reshape(4, order="F")
        choi += np.outer(vector, vector.conj())

    return choi


def validate_choi_matrix(choi_matrix, tolerance=1e-10):
    """Validate a trace-preserving, completely positive qubit Choi matrix."""
    tolerance = _validate_tolerance(tolerance)
    choi = _validate_matrix(choi_matrix, "choi_matrix")

    if choi.shape != (4, 4):
        raise ValueError("Choi matrix must have shape (4, 4)")

    if not np.allclose(choi, choi.conj().T, atol=tolerance):
        raise ValueError("Choi matrix must be Hermitian")

    if np.min(np.linalg.eigvalsh(choi)) < -tolerance:
        raise ValueError("Choi matrix must be positive semidefinite")

    # Choi indices are (input, output, input, output).
    reshaped = choi.reshape(2, 2, 2, 2)

    # Trace over output indices.
    partial_trace_output = np.einsum("aibi->ab", reshaped)

    if not np.allclose(partial_trace_output, IDENTITY, atol=tolerance):
        raise ValueError("Choi matrix does not represent a trace-preserving channel")

    return True


def kraus_to_chi(kraus_operators):
    """
    Convert Kraus operators into the Pauli-basis chi matrix.

    E(rho) = sum_mn chi_mn P_m rho P_n dagger
    """
    operators = _validate_kraus_operators(kraus_operators)
    validate_kraus_channel(operators)

    chi = np.zeros((4, 4), dtype=complex)

    for operator in operators:
        coefficients = np.array(
            [np.trace(p.conj().T @ operator) / 2.0 for p in PAULI_BASIS],
            dtype=complex,
        )
        chi += np.outer(coefficients, coefficients.conj())

    return chi


def chi_to_choi(chi_matrix):
    """Convert a Pauli-basis chi matrix to an unnormalized Choi matrix."""
    chi = _validate_matrix(chi_matrix, "chi_matrix")

    if chi.shape != (4, 4):
        raise ValueError("Chi matrix must have shape (4, 4)")

    vectors = [p.reshape(4, order="F") for p in PAULI_BASIS]
    choi = np.zeros((4, 4), dtype=complex)

    for m in range(4):
        for n in range(4):
            choi += chi[m, n] * np.outer(vectors[m], vectors[n].conj())

    return choi


def choi_to_chi(choi_matrix):
    """Convert a valid Choi matrix into the Pauli-basis chi representation."""
    choi = _validate_matrix(choi_matrix, "choi_matrix")

    if choi.shape != (4, 4):
        raise ValueError("Choi matrix must have shape (4, 4)")

    validate_choi_matrix(choi)

    vectors = [p.reshape(4, order="F") for p in PAULI_BASIS]
    chi = np.zeros((4, 4), dtype=complex)

    for m in range(4):
        for n in range(4):
            chi[m, n] = vectors[m].conj() @ choi @ vectors[n] / 4.0

    return chi


def validate_chi_matrix(chi_matrix, tolerance=1e-10):
    """Validate a physical, trace-preserving Pauli-basis chi matrix."""
    tolerance = _validate_tolerance(tolerance)
    chi = _validate_matrix(chi_matrix, "chi_matrix")

    if chi.shape != (4, 4):
        raise ValueError("Chi matrix must have shape (4, 4)")

    if not np.allclose(chi, chi.conj().T, atol=tolerance):
        raise ValueError("Chi matrix must be Hermitian")

    if np.min(np.linalg.eigvalsh(chi)) < -tolerance:
        raise ValueError("Chi matrix must be positive semidefinite")

    validate_choi_matrix(chi_to_choi(chi), tolerance)
    return True


def reconstruct_kraus_operators(chi_matrix, tolerance=1e-10):
    """Reconstruct Kraus operators using chi-matrix eigendecomposition."""
    tolerance = _validate_tolerance(tolerance)
    chi = _validate_matrix(chi_matrix, "chi_matrix")

    if chi.shape != (4, 4):
        raise ValueError("Chi matrix must have shape (4, 4)")

    if not np.allclose(chi, chi.conj().T, atol=tolerance):
        raise ValueError("Chi matrix must be Hermitian")

    eigenvalues, eigenvectors = np.linalg.eigh(chi)

    if np.min(eigenvalues) < -tolerance:
        raise ValueError("Chi matrix must be positive semidefinite")

    kraus = []

    for index, eigenvalue in enumerate(eigenvalues):
        if eigenvalue <= tolerance:
            continue

        coefficients = np.sqrt(eigenvalue) * eigenvectors[:, index]

        operator = sum(
            (coefficients[m] * PAULI_BASIS[m] for m in range(4)),
            np.zeros((2, 2), dtype=complex),
        )
        kraus.append(operator)

    if not kraus:
        raise ValueError("Chi matrix does not define a nonzero channel")

    validate_kraus_channel(kraus, tolerance=max(tolerance, 1e-8))
    return kraus


def reconstruct_process_from_choi(choi_matrix, tolerance=1e-10):
    """Reconstruct Kraus operators from a valid Choi matrix."""
    chi = choi_to_chi(choi_matrix)
    return reconstruct_kraus_operators(chi, tolerance)


def process_fidelity(ideal_kraus_operators, reconstructed_kraus_operators):
    """
    Calculate entanglement/process fidelity between two qubit channels.

    F_process = Tr(J_ideal J_actual) / 4
    """
    ideal = create_choi_matrix(ideal_kraus_operators)
    actual = create_choi_matrix(reconstructed_kraus_operators)

    fidelity = np.trace(ideal @ actual) / 4.0

    return float(np.clip(np.real_if_close(fidelity).real, 0.0, 1.0))


def average_gate_fidelity(ideal_kraus_operators, reconstructed_kraus_operators):
    """Calculate average gate fidelity from process fidelity."""
    fidelity = process_fidelity(
        ideal_kraus_operators,
        reconstructed_kraus_operators,
    )
    return float((2.0 * fidelity + 1.0) / 3.0)


def prepare_process_input_states():
    """Return four linearly independent single-qubit input states."""
    zero = np.array([1, 0], dtype=complex)
    one = np.array([0, 1], dtype=complex)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    return {
        "zero": np.outer(zero, zero.conj()),
        "one": np.outer(one, one.conj()),
        "plus": np.outer(plus, plus.conj()),
        "plus_i": np.outer(plus_i, plus_i.conj()),
    }


def simulate_process_outputs(kraus_operators):
    """Simulate ideal output density matrices for the four input states."""
    validate_kraus_channel(kraus_operators)
    inputs = prepare_process_input_states()

    return {
        name: apply_quantum_channel(rho, kraus_operators)
        for name, rho in inputs.items()
    }


def reconstruct_choi_from_output_states(output_states, tolerance=1e-10):
    """
    Reconstruct the Choi matrix from outputs for |0>, |1>, |+>, |+i>.

    The reconstructed Choi matrix uses input tensor output ordering.
    """
    tolerance = _validate_tolerance(tolerance)

    required = ("zero", "one", "plus", "plus_i")

    if not hasattr(output_states, "keys"):
        raise ValueError("output_states must be a mapping")

    if any(key not in output_states for key in required):
        raise ValueError("output_states must contain zero, one, plus and plus_i")

    outputs = {
        key: _validate_density_matrix(output_states[key], tolerance)
        for key in required
    }

    rho_zero = outputs["zero"]
    rho_one = outputs["one"]
    rho_plus = outputs["plus"]
    rho_plus_i = outputs["plus_i"]

    real_coherence = 2 * rho_plus - rho_zero - rho_one
    imaginary_coherence = 2 * rho_plus_i - rho_zero - rho_one

    output_01 = (real_coherence + 1j * imaginary_coherence) / 2.0
    output_10 = output_01.conj().T

    # Choi matrix blocks are indexed by input row and input column.
    choi = np.zeros((4, 4), dtype=complex)
    choi[0:2, 0:2] = rho_zero
    choi[0:2, 2:4] = output_01
    choi[2:4, 0:2] = output_10
    choi[2:4, 2:4] = rho_one

    if not np.allclose(choi, choi.conj().T, atol=tolerance):
        raise ValueError("Reconstructed Choi matrix is not Hermitian")

    return choi


def reconstruct_process_from_outputs(output_states, tolerance=1e-10):
    """Reconstruct Choi matrix, chi matrix and Kraus operators from outputs."""
    choi = reconstruct_choi_from_output_states(output_states, tolerance)
    validate_choi_matrix(choi, tolerance)

    chi = choi_to_chi(choi)
    kraus = reconstruct_kraus_operators(chi, tolerance)

    return {
        "choi_matrix": choi,
        "chi_matrix": chi,
        "kraus_operators": kraus,
    }


def process_tomography(kraus_operators):
    """Perform ideal single-qubit process tomography."""
    validate_kraus_channel(kraus_operators)

    input_states = prepare_process_input_states()
    output_states = simulate_process_outputs(kraus_operators)
    result = reconstruct_process_from_outputs(output_states)

    return {
        "input_states": input_states,
        "output_states": output_states,
        "choi_matrix": result["choi_matrix"],
        "chi_matrix": result["chi_matrix"],
        "kraus_operators": result["kraus_operators"],
    }


def create_depolarizing_channel(probability):
    """
    Create E(rho) = (1-p)rho + p I/2, with 0 <= p <= 1.
    """
    p = _validate_probability(probability)

    return [
        np.sqrt(1 - 3 * p / 4) * IDENTITY,
        np.sqrt(p / 4) * PAULI_X,
        np.sqrt(p / 4) * PAULI_Y,
        np.sqrt(p / 4) * PAULI_Z,
    ]


def _validate_probability(probability):
    if (
        isinstance(probability, (bool, np.bool_))
        or not np.isscalar(probability)
        or not np.isreal(probability)
        or not np.isfinite(probability)
        or probability < 0
        or probability > 1
    ):
        raise ValueError("probability must be a real number between 0 and 1")
    return float(probability)


def create_bit_flip_channel(probability):
    """Create a bit-flip channel."""
    p = _validate_probability(probability)
    return [
        np.sqrt(1 - p) * IDENTITY,
        np.sqrt(p) * PAULI_X,
    ]


def create_phase_flip_channel(probability):
    """Create a phase-flip channel."""
    p = _validate_probability(probability)
    return [
        np.sqrt(1 - p) * IDENTITY,
        np.sqrt(p) * PAULI_Z,
    ]


def create_identity_channel():
    """Return the identity channel."""
    return [IDENTITY.copy()]


def create_unitary_channel(unitary):
    """Create a channel from a 2x2 unitary operator."""
    operator = _validate_qubit_operator(unitary, "unitary")

    if not np.allclose(operator.conj().T @ operator, IDENTITY, atol=1e-10):
        raise ValueError("Operator must be unitary")

    return [operator]


def identify_dominant_pauli_process(chi_matrix):
    """Identify the largest diagonal Pauli contribution in a chi matrix."""
    chi = _validate_matrix(chi_matrix, "chi_matrix")

    if chi.shape != (4, 4):
        raise ValueError("Chi matrix must have shape (4, 4)")

    diagonal = np.real(np.diag(chi))
    index = int(np.argmax(diagonal))

    return {
        "dominant_process": BASIS_LABELS[index],
        "weight": float(diagonal[index]),
    }
