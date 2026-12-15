import numpy as np

from .measurement import measure_circuit


def _validate_probability(value, name):
    if (
        not isinstance(value, (int, float, np.integer, np.floating))
        or isinstance(value, bool)
        or not np.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be between 0 and 1.")


def _validate_counts(counts, number_of_qubits=None):
    if not isinstance(counts, dict) or not counts:
        raise ValueError("Counts must be a non-empty dictionary.")

    validated = {}

    for bitstring, count in counts.items():
        if not isinstance(bitstring, str):
            raise ValueError("Bitstrings must be strings.")

        if not bitstring or any(bit not in "01" for bit in bitstring):
            raise ValueError("Bitstrings must contain only 0 and 1.")

        if number_of_qubits is not None and len(bitstring) != number_of_qubits:
            raise ValueError("All bitstrings must have the expected length.")

        if (
            not isinstance(count, (int, float, np.integer, np.floating))
            or isinstance(count, bool)
            or not np.isfinite(count)
            or count < 0
        ):
            raise ValueError("Counts must be finite and non-negative.")

        validated[bitstring] = float(count)

    lengths = {len(bitstring) for bitstring in validated}

    if len(lengths) != 1:
        raise ValueError("All bitstrings must have the same length.")

    if sum(validated.values()) <= 0:
        raise ValueError("The total count must be positive.")

    return validated


def _validate_readout_model(readout_model):
    if not isinstance(readout_model, (list, tuple)) or not readout_model:
        raise ValueError("Readout model must be a non-empty list of matrices.")

    validated = []

    for matrix in readout_model:
        matrix = np.asarray(matrix, dtype=float)

        if matrix.shape != (2, 2):
            raise ValueError("Each readout matrix must have shape (2, 2).")

        if not np.all(np.isfinite(matrix)):
            raise ValueError("Readout matrices must contain finite values.")

        if np.any(matrix < 0) or np.any(matrix > 1):
            raise ValueError("Readout probabilities must be between 0 and 1.")

        if not np.allclose(matrix.sum(axis=0), 1.0, atol=1e-10):
            raise ValueError("Each readout matrix column must sum to one.")

        validated.append(matrix.copy())

    return validated


def create_readout_error_model(
    number_of_qubits,
    p_0_to_1=0.02,
    p_1_to_0=0.02
):
    """
    Create an independent asymmetric readout-error model.

    Matrix convention:
        rows    = observed bit
        columns = true bit

        [[P(0 observed | 0 true), P(0 observed | 1 true)],
         [P(1 observed | 0 true), P(1 observed | 1 true)]]
    """

    if (
        not isinstance(number_of_qubits, int)
        or isinstance(number_of_qubits, bool)
        or number_of_qubits <= 0
    ):
        raise ValueError("Number of qubits must be a positive integer.")

    _validate_probability(p_0_to_1, "p_0_to_1")
    _validate_probability(p_1_to_0, "p_1_to_0")

    matrix = np.array(
        [
            [1.0 - p_0_to_1, p_1_to_0],
            [p_0_to_1, 1.0 - p_1_to_0],
        ],
        dtype=float
    )

    return [matrix.copy() for _ in range(number_of_qubits)]


def validate_readout_error_model(readout_model, number_of_qubits=None):
    """Validate and return a readout model."""

    validated = _validate_readout_model(readout_model)

    if number_of_qubits is not None:
        if (
            not isinstance(number_of_qubits, int)
            or isinstance(number_of_qubits, bool)
            or number_of_qubits <= 0
        ):
            raise ValueError("Number of qubits must be a positive integer.")

        if len(validated) != number_of_qubits:
            raise ValueError("Readout model size does not match qubit count.")

    return True


def apply_readout_noise_to_bitstring(bitstring, readout_model, rng=None):
    """Apply independent readout errors to a measured bitstring."""

    if not isinstance(bitstring, str) or not bitstring:
        raise ValueError("Bitstring must be a non-empty string.")

    if any(bit not in "01" for bit in bitstring):
        raise ValueError("Bitstring must contain only 0 and 1.")

    model = _validate_readout_model(readout_model)

    if len(bitstring) != len(model):
        raise ValueError("Bitstring length must match readout model size.")

    if rng is None:
        rng = np.random.default_rng()

    observed = []

    for qubit, true_bit in enumerate(bitstring):
        probabilities = model[qubit][:, int(true_bit)]

        observed_bit = rng.choice(
            [0, 1],
            p=probabilities
        )

        observed.append(str(observed_bit))

    return "".join(observed)


def apply_readout_noise_to_counts(counts, readout_model, seed=None):
    """Apply readout noise to existing measurement counts."""

    model = _validate_readout_model(readout_model)
    counts = _validate_counts(counts, len(model))
    rng = np.random.default_rng(seed)

    noisy_counts = {}

    for bitstring, count in counts.items():
        if not float(count).is_integer():
            raise ValueError("Input counts must be integers.")

        for _ in range(int(count)):
            observed = apply_readout_noise_to_bitstring(
                bitstring,
                model,
                rng
            )

            noisy_counts[observed] = noisy_counts.get(observed, 0) + 1

    return noisy_counts


def measure_circuit_with_readout_noise(
    circuit,
    shots=1000,
    initial_state=None,
    readout_model=None,
    seed=None
):
    """
    Measure a circuit with optional classical readout errors.

    Quantum evolution remains ideal. Readout noise is applied after
    the ideal measurement outcomes have been sampled.
    """

    if readout_model is None:
        raise ValueError("A readout model must be provided.")
    model = _validate_readout_model(readout_model)
 
    if len(model) != circuit.number_of_qubits:
     raise ValueError("Readout model size does not match circuit qubit count.")

    ideal_counts = measure_circuit(
        circuit,
        shots=shots,
        initial_state=initial_state,
        seed=seed
    )

    return apply_readout_noise_to_counts(
        ideal_counts,
        model,
        seed=seed
    )


def calibrate_readout_error_model(zero_counts, one_counts):
    """
    Estimate per-qubit readout matrices from calibration experiments.

    zero_counts: results after preparing |00...0>
    one_counts:  results after preparing |11...1>
    """

    zero_counts = _validate_counts(zero_counts)
    one_counts = _validate_counts(one_counts)
    
    number_of_qubits = len(next(iter(zero_counts)))

    if len(next(iter(one_counts))) != number_of_qubits:
        raise ValueError("Calibration bitstring lengths must match.")

    total_zero = sum(zero_counts.values())
    total_one = sum(one_counts.values())

    matrices = []

    for qubit in range(number_of_qubits):
        observed_ones_from_zero = sum(
            count
            for bitstring, count in zero_counts.items()
            if bitstring[qubit] == "1"
        )

        observed_zeros_from_one = sum(
            count
            for bitstring, count in one_counts.items()
            if bitstring[qubit] == "0"
        )

        p_0_to_1 = observed_ones_from_zero / total_zero
        p_1_to_0 = observed_zeros_from_one / total_one

        matrices.append(
            np.array(
                [
                    [1.0 - p_0_to_1, p_1_to_0],
                    [p_0_to_1, 1.0 - p_1_to_0],
                ],
                dtype=float
            )
        )

    return matrices


def build_readout_confusion_matrix(readout_model):
    """
    Build the full multi-qubit confusion matrix.

    Rows correspond to observed bitstrings.
    Columns correspond to true bitstrings.
    Qubit 0 is the most significant bit.
    """

    model = _validate_readout_model(readout_model)

    confusion_matrix = model[0].copy()

    for matrix in model[1:]:
        confusion_matrix = np.kron(confusion_matrix, matrix)

    return confusion_matrix


def mitigate_readout_counts(
    noisy_counts,
    readout_model,
    method="least_squares"
):
    """
    Mitigate readout errors using a calibrated confusion matrix.

    Returns floating-point corrected counts. Finite-shot inversion
    can produce small negative values; they are not silently clipped.
    """

    model = _validate_readout_model(readout_model)
    number_of_qubits = len(model)

    noisy_counts = _validate_counts(
        noisy_counts,
        number_of_qubits
    )

    if method != "least_squares":
        raise ValueError("Supported method is 'least_squares'.")

    dimension = 2 ** number_of_qubits

    observed = np.zeros(dimension, dtype=float)

    for bitstring, count in noisy_counts.items():
        index = int(bitstring, 2)
        observed[index] = count

    total_shots = observed.sum()
    observed_probabilities = observed / total_shots

    confusion_matrix = build_readout_confusion_matrix(model)

    corrected_probabilities = np.linalg.pinv(
        confusion_matrix
    ) @ observed_probabilities

    corrected_counts = corrected_probabilities * total_shots

    return {
        format(index, f"0{number_of_qubits}b"): float(corrected_counts[index])
        for index in range(dimension)
    }


def readout_mitigation_report(noisy_counts, corrected_counts):
    """Summarize raw and mitigated measurement distributions."""

    noisy_counts = _validate_counts(noisy_counts)
    corrected_counts = _validate_counts(corrected_counts)

    noisy_total = sum(noisy_counts.values())
    corrected_total = sum(corrected_counts.values())

    noisy_probabilities = {
        key: value / noisy_total
        for key, value in noisy_counts.items()
    }

    corrected_probabilities = {
        key: value / corrected_total
        for key, value in corrected_counts.items()
    }

    return {
        "noisy_probabilities": noisy_probabilities,
        "corrected_probabilities": corrected_probabilities,
        "total_shots": noisy_total,
    }