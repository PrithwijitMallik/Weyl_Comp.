import numpy as np
import pytest

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import IDENTITY, PAULI_X

from weyl.quantum.computing.readout_noise import (
    create_readout_error_model,
    validate_readout_error_model,
    apply_readout_noise_to_bitstring,
    apply_readout_noise_to_counts,
    measure_circuit_with_readout_noise,
    calibrate_readout_error_model,
    build_readout_confusion_matrix,
    mitigate_readout_counts,
    readout_mitigation_report,
)


def test_create_readout_error_model():
    model = create_readout_error_model(2, 0.1, 0.2)

    assert len(model) == 2
    np.testing.assert_allclose(
        model[0],
        [[0.9, 0.2], [0.1, 0.8]]
    )


def test_model_validation():
    model = create_readout_error_model(2)
    assert validate_readout_error_model(model, 2)


def test_model_rejects_wrong_qubit_count():
    model = create_readout_error_model(2)

    with pytest.raises(ValueError):
        validate_readout_error_model(model, 3)


@pytest.mark.parametrize(
    "args",
    [
        (0, 0.1, 0.1),
        (-1, 0.1, 0.1),
        (2, -0.1, 0.1),
        (2, 0.1, 1.1),
    ]
)
def test_invalid_model_parameters(args):
    with pytest.raises(ValueError):
        create_readout_error_model(*args)


def test_bitstring_without_errors():
    model = create_readout_error_model(2, 0, 0)
    result = apply_readout_noise_to_bitstring(
        "01",
        model,
        np.random.default_rng(1)
    )
    assert result == "01"


def test_bitstring_with_certain_flip():
    model = create_readout_error_model(2, 1, 1)
    result = apply_readout_noise_to_bitstring(
        "01",
        model,
        np.random.default_rng(1)
    )
    assert result == "10"


def test_bitstring_length_validation():
    model = create_readout_error_model(2)

    with pytest.raises(ValueError):
        apply_readout_noise_to_bitstring("0", model)


def test_counts_without_errors():
    model = create_readout_error_model(2, 0, 0)
    counts = {"00": 50, "11": 50}

    result = apply_readout_noise_to_counts(
        counts,
        model,
        seed=1
    )

    assert result == counts


def test_counts_with_certain_flips():
    model = create_readout_error_model(2, 1, 1)
    counts = {"00": 10, "11": 5}

    result = apply_readout_noise_to_counts(
        counts,
        model,
        seed=1
    )

    assert result == {"11": 10, "00": 5}


def test_counts_preserve_total_shots():
    model = create_readout_error_model(2, 0.1, 0.1)
    counts = {"00": 100, "01": 50}

    result = apply_readout_noise_to_counts(
        counts,
        model,
        seed=42
    )

    assert sum(result.values()) == 150


def test_calibration():
    zero_counts = {"00": 900, "01": 100}
    one_counts = {"10": 200, "11": 800}

    model = calibrate_readout_error_model(
        zero_counts,
        one_counts
    )

    assert len(model) == 2

    np.testing.assert_allclose(
    model[0],
    [[1.0, 0.0], [0.0, 1.0]]
)

    np.testing.assert_allclose(
    model[1],
    [[0.9, 0.2], [0.1, 0.8]]
)


def test_calibration_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        calibrate_readout_error_model(
            {"0": 100},
            {"00": 100}
        )


def test_confusion_matrix_single_qubit():
    model = create_readout_error_model(1, 0.1, 0.2)

    matrix = build_readout_confusion_matrix(model)

    np.testing.assert_allclose(
        matrix,
        [[0.9, 0.2], [0.1, 0.8]]
    )


def test_confusion_matrix_two_qubits():
    model = create_readout_error_model(2, 0, 0)

    matrix = build_readout_confusion_matrix(model)

    np.testing.assert_allclose(matrix, np.eye(4))


def test_confusion_matrix_columns_sum_to_one():
    model = create_readout_error_model(3, 0.05, 0.08)

    matrix = build_readout_confusion_matrix(model)

    np.testing.assert_allclose(
        matrix.sum(axis=0),
        np.ones(8)
    )


def test_mitigation_identity_model():
    model = create_readout_error_model(1, 0, 0)
    counts = {"0": 70, "1": 30}

    corrected = mitigate_readout_counts(counts, model)

    assert corrected["0"] == pytest.approx(70)
    assert corrected["1"] == pytest.approx(30)


def test_mitigation_recovers_distribution():
    model = create_readout_error_model(1, 0.1, 0.1)

    true_probabilities = np.array([0.8, 0.2])
    confusion = build_readout_confusion_matrix(model)

    observed = confusion @ true_probabilities

    counts = {
        "0": observed[0] * 100000,
        "1": observed[1] * 100000,
    }

    corrected = mitigate_readout_counts(counts, model)

    assert corrected["0"] == pytest.approx(80000, abs=1e-6)
    assert corrected["1"] == pytest.approx(20000, abs=1e-6)


def test_mitigation_two_qubits():
    model = create_readout_error_model(2, 0, 0)
    counts = {"00": 50, "01": 20, "10": 20, "11": 10}

    corrected = mitigate_readout_counts(counts, model)

    for bitstring, count in counts.items():
        assert corrected[bitstring] == pytest.approx(count)


def test_mitigation_rejects_unknown_method():
    model = create_readout_error_model(1)

    with pytest.raises(ValueError):
        mitigate_readout_counts(
            {"0": 10},
            model,
            method="unknown"
        )


def test_measurement_with_readout_noise():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(IDENTITY, 0)

    model = create_readout_error_model(1, 0, 0)

    counts = measure_circuit_with_readout_noise(
        circuit,
        shots=100,
        readout_model=model,
        seed=42
    )

    assert counts == {"0": 100}


def test_measurement_readout_noise_can_flip_all_bits():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(IDENTITY, 0)

    model = create_readout_error_model(1, 1, 1)

    counts = measure_circuit_with_readout_noise(
        circuit,
        shots=100,
        readout_model=model,
        seed=42
    )

    assert counts == {"1": 100}


def test_measurement_after_x_gate():
    circuit = QuantumCircuit(1)
    circuit.add_single_qubit_gate(PAULI_X, 0)

    model = create_readout_error_model(1, 0, 0)

    counts = measure_circuit_with_readout_noise(
        circuit,
        shots=100,
        readout_model=model,
        seed=42
    )

    assert counts == {"1": 100}


def test_measurement_requires_model():
    circuit = QuantumCircuit(1)

    with pytest.raises(ValueError):
        measure_circuit_with_readout_noise(circuit)


def test_report():
    noisy = {"0": 80, "1": 20}
    corrected = {"0": 90.0, "1": 10.0}

    report = readout_mitigation_report(noisy, corrected)

    assert report["total_shots"] == 100
    assert report["noisy_probabilities"]["0"] == pytest.approx(0.8)
    assert report["corrected_probabilities"]["0"] == pytest.approx(0.9)