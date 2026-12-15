
import numpy as np
import pytest

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import PAULI_X, HADAMARD
from weyl.quantum.computing.quantum_counting import (
    build_counting_oracle,
    build_counting_diffusion,
    build_grover_operator,
    build_controlled_grover_power,
    build_quantum_counting_circuit,
    estimate_marked_states_from_phase,
    simulate_quantum_counting,
    sample_quantum_counting,
    run_quantum_counting,
)
from weyl.quantum.computing.simulator import simulate_circuit


# =========================================================
# 1. Counting oracle
# =========================================================

def test_counting_oracle_marks_selected_states():
    oracle = build_counting_oracle(3, [1, 5])

    assert oracle.shape == (8, 8)
    assert oracle[1, 1] == -1
    assert oracle[5, 5] == -1
    assert oracle[0, 0] == 1
    assert oracle[7, 7] == 1


def test_counting_oracle_allows_zero_marked_states():
    oracle = build_counting_oracle(2, [])

    assert np.allclose(oracle, np.eye(4))


def test_counting_oracle_allows_all_marked_states():
    oracle = build_counting_oracle(2, [0, 1, 2, 3])

    assert np.allclose(oracle, -np.eye(4))


def test_counting_oracle_is_unitary():
    oracle = build_counting_oracle(3, [1, 3])

    assert np.allclose(
        oracle.conj().T @ oracle,
        np.eye(8)
    )


def test_counting_oracle_rejects_invalid_qubit_count():
    with pytest.raises(ValueError):
        build_counting_oracle(0, [0])


def test_counting_oracle_rejects_invalid_marked_state():
    with pytest.raises(ValueError):
        build_counting_oracle(2, [4])


def test_counting_oracle_rejects_negative_marked_state():
    with pytest.raises(ValueError):
        build_counting_oracle(2, [-1])


def test_counting_oracle_rejects_duplicate_states():
    with pytest.raises(ValueError):
        build_counting_oracle(2, [1, 1])


# =========================================================
# 2. Diffusion and Grover operators
# =========================================================

def test_counting_diffusion_is_unitary():
    diffusion = build_counting_diffusion(2)

    assert np.allclose(
        diffusion.conj().T @ diffusion,
        np.eye(4)
    )


def test_counting_diffusion_is_hermitian():
    diffusion = build_counting_diffusion(2)

    assert np.allclose(
        diffusion.conj().T,
        diffusion
    )


def test_grover_operator_is_unitary():
    grover = build_grover_operator(2, [1])

    assert np.allclose(
        grover.conj().T @ grover,
        np.eye(4)
    )


def test_grover_operator_has_correct_dimensions():
    grover = build_grover_operator(3, [2])

    assert grover.shape == (8, 8)


# =========================================================
# 3. Controlled Grover powers
# =========================================================

def test_controlled_grover_power_has_correct_dimensions():
    grover = build_grover_operator(2, [1])

    controlled = build_controlled_grover_power(
        grover,
        2
    )

    assert controlled.shape == (8, 8)


def test_controlled_grover_power_is_unitary():
    grover = build_grover_operator(2, [1])

    controlled = build_controlled_grover_power(
        grover,
        2
    )

    assert np.allclose(
        controlled.conj().T @ controlled,
        np.eye(8)
    )


def test_controlled_grover_power_has_identity_control_zero_block():
    grover = build_grover_operator(2, [1])

    controlled = build_controlled_grover_power(
        grover,
        1
    )

    assert np.allclose(
        controlled[:4, :4],
        np.eye(4)
    )


def test_controlled_grover_power_rejects_zero_power():
    grover = build_grover_operator(2, [1])

    with pytest.raises(ValueError):
        build_controlled_grover_power(grover, 0)


# =========================================================
# 4. Multi-qubit gate support
# =========================================================

def test_multi_qubit_gate_supports_three_qubits():
    circuit = QuantumCircuit(3)

    gate = np.kron(PAULI_X, np.eye(2))

    circuit.add_multi_qubit_gate(
        gate,
        (0, 1)
    )

    assert len(circuit.operations) == 1


def test_multi_qubit_gate_simulation():
    circuit = QuantumCircuit(3)

    # Prepare |100>.
    circuit.add_single_qubit_gate(PAULI_X, 0)

    # Controlled-X with qubits 0 and 2 as ordered targets.
    controlled_x = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ], dtype=complex)

    circuit.add_multi_qubit_gate(
        controlled_x,
        (0, 2)
    )

    state = simulate_circuit(circuit)

    expected = np.zeros(8, dtype=complex)
    expected[5] = 1

    assert np.allclose(state, expected)


def test_multi_qubit_gate_preserves_norm():
    circuit = QuantumCircuit(3)

    circuit.add_single_qubit_gate(HADAMARD, 0)

    gate = np.kron(PAULI_X, np.eye(2))

    circuit.add_multi_qubit_gate(
        gate,
        (1, 2)
    )

    state = simulate_circuit(circuit)

    assert np.isclose(np.linalg.norm(state), 1.0)


def test_multi_qubit_gate_rejects_duplicate_targets():
    circuit = QuantumCircuit(3)

    with pytest.raises(ValueError):
        circuit.add_multi_qubit_gate(
            np.eye(4),
            (0, 0)
        )


def test_multi_qubit_gate_rejects_invalid_dimension():
    circuit = QuantumCircuit(3)

    with pytest.raises(ValueError):
        circuit.add_multi_qubit_gate(
            np.eye(2),
            (0, 1)
        )


def test_circuit_accepts_multi_qubit_operation():
    circuit = QuantumCircuit(3)

    circuit.add_multi_qubit_gate(
        np.eye(4),
        (0, 2)
    )

    assert circuit.operations[0][0] == "multi"


# =========================================================
# 5. Quantum Counting circuit
# =========================================================

def test_quantum_counting_circuit_qubit_count():
    circuit = build_quantum_counting_circuit(
        2,
        [1],
        3
    )

    assert circuit.number_of_qubits == 5


def test_quantum_counting_circuit_contains_multi_qubit_gates():
    circuit = build_quantum_counting_circuit(
        2,
        [1],
        2
    )

    assert any(
        operation[0] == "multi"
        for operation in circuit.operations
    )


# =========================================================
# 6. Phase conversion
# =========================================================

def test_phase_conversion_zero_phase():
    estimate = estimate_marked_states_from_phase(
        0.0,
        2
    )

    assert np.isclose(estimate, 0.0)


def test_phase_conversion_half_phase():
    estimate = estimate_marked_states_from_phase(
        0.5,
        2
    )

    assert np.isclose(estimate, 4.0)


def test_phase_conversion_complementary_phases():
    first = estimate_marked_states_from_phase(
        0.2,
        3
    )

    second = estimate_marked_states_from_phase(
        0.8,
        3
    )

    assert np.isclose(first, second)


def test_phase_conversion_known_solution_count():
    phase = np.arcsin(np.sqrt(2 / 8)) / np.pi

    estimate = estimate_marked_states_from_phase(
        phase,
        3
    )

    assert np.isclose(estimate, 2.0)


def test_phase_conversion_rejects_invalid_phase():
    with pytest.raises(ValueError):
        estimate_marked_states_from_phase(1.2, 2)


# =========================================================
# 7. Quantum Counting simulation
# =========================================================

def test_simulation_probability_distribution_normalized():
    result = simulate_quantum_counting(
        2,
        [1],
        3
    )

    probabilities = result["probabilities"]

    assert isinstance(probabilities, np.ndarray)
    assert np.isclose(np.sum(probabilities), 1.0)


def test_simulation_returns_normalized_state():
    result = simulate_quantum_counting(
        2,
        [1],
        3
    )

    assert np.isclose(
        np.linalg.norm(result["state"]),
        1.0
    )


def test_zero_marked_states_are_estimated_as_zero():
    result = simulate_quantum_counting(
        2,
        [],
        3
    )

    assert np.isclose(
        result["estimated_marked_states"],
        0.0
    )


def test_all_marked_states_are_estimated_correctly():
    result = simulate_quantum_counting(
        2,
        [0, 1, 2, 3],
        3
    )

    assert np.isclose(
        result["estimated_marked_states"],
        4.0
    )


def test_two_marked_states_estimate_is_within_finite_resolution():
    result = simulate_quantum_counting(
        3,
        [1, 5],
        4
    )

    estimate = result["estimated_marked_states"]

    assert np.isfinite(estimate)
    assert abs(estimate - 2.0) < 0.5


def test_one_marked_state_estimate_does_not_worsen_with_resolution():
    low_resolution = simulate_quantum_counting(
        2,
        [1],
        3
    )

    high_resolution = simulate_quantum_counting(
        2,
        [1],
        7
    )

    low_error = abs(
        low_resolution["estimated_marked_states"] - 1
    )

    high_error = abs(
        high_resolution["estimated_marked_states"] - 1
    )

    assert high_error <= low_error + 1e-10


# =========================================================
# 8. Sampling
# =========================================================

def test_sampling_returns_requested_shots():
    result = sample_quantum_counting(
        2,
        [1],
        3,
        shots=1000,
        seed=42
    )

    assert result["shots"] == 1000
    assert len(result["measurement_integers"]) == 1000


def test_sampling_is_reproducible():
    first = sample_quantum_counting(
        2,
        [1],
        3,
        shots=1000,
        seed=42
    )

    second = sample_quantum_counting(
        2,
        [1],
        3,
        shots=1000,
        seed=42
    )

    assert np.array_equal(
        first["measurement_integers"],
        second["measurement_integers"]
    )


def test_sampling_counts_sum_to_shots():
    result = sample_quantum_counting(
        3,
        [1, 5],
        4,
        shots=500,
        seed=7
    )

    assert sum(result["measurement_counts"].values()) == 500


def test_sampling_returns_estimate_statistics():
    result = sample_quantum_counting(
        2,
        [1],
        3,
        shots=500,
        seed=42
    )

    assert np.isfinite(result["sample_mean"])
    assert np.isfinite(result["sample_std"])
    assert np.isfinite(result["sample_median"])


# =========================================================
# 9. Complete workflow
# =========================================================

def test_run_quantum_counting_returns_statistics():
    result = run_quantum_counting(
        2,
        [1],
        3,
        shots=1000,
        seed=42
    )

    assert "estimated_marked_states" in result
    assert "probabilities" in result
    assert "measurement_counts" in result
    assert "actual_marked_states" not in result

    assert result["number_of_marked_states"] == 1
    assert result["shots"] == 1000

    assert sum(
        result["measurement_counts"].values()
    ) == 1000


def test_sampling_rejects_zero_shots():
    with pytest.raises(ValueError):
        sample_quantum_counting(
            2,
            [1],
            3,
            shots=0
        )
