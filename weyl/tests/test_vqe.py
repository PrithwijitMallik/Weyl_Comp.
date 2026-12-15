
import numpy as np
import pytest

from weyl.quantum.computing.vqe import (
    hardware_efficient_ansatz,
    calculate_energy,
    vqe_energy,
    exact_ground_state_energy,
    run_vqe,
)


def test_ansatz_returns_normalized_state():
    parameters = np.zeros((2, 2, 2))
    state = hardware_efficient_ansatz(parameters, 2)
    assert np.isclose(np.linalg.norm(state), 1.0)


def test_ansatz_single_qubit():
    parameters = np.zeros((1, 1, 2))
    state = hardware_efficient_ansatz(parameters, 1)
    np.testing.assert_allclose(state, [1, 0])


def test_ansatz_rejects_invalid_parameter_shape():
    with pytest.raises(ValueError):
        hardware_efficient_ansatz(np.zeros((2, 2)), 2)


def test_ansatz_rejects_nonfinite_parameters():
    parameters = np.zeros((1, 1, 2))
    parameters[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        hardware_efficient_ansatz(parameters, 1)


def test_calculate_energy_ground_state():
    hamiltonian = np.diag([0.0, 1.0])
    state = np.array([1.0, 0.0])
    assert calculate_energy(hamiltonian, state) == pytest.approx(0.0)


def test_calculate_energy_excited_state():
    hamiltonian = np.diag([0.0, 1.0])
    state = np.array([0.0, 1.0])
    assert calculate_energy(hamiltonian, state) == pytest.approx(1.0)


def test_calculate_energy_superposition():
    hamiltonian = np.diag([0.0, 2.0])
    state = np.array([1.0, 1.0]) / np.sqrt(2)
    assert calculate_energy(hamiltonian, state) == pytest.approx(1.0)


def test_calculate_energy_rejects_nonhermitian():
    hamiltonian = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError):
        calculate_energy(hamiltonian, [1, 0])


def test_calculate_energy_rejects_unnormalized_state():
    with pytest.raises(ValueError):
        calculate_energy(np.eye(2), [1, 1])


def test_exact_ground_state_energy():
    hamiltonian = np.diag([-1.0, 1.0])
    assert exact_ground_state_energy(hamiltonian) == pytest.approx(-1.0)


def test_exact_energy_rejects_non_power_of_two_dimension():
    with pytest.raises(ValueError):
        exact_ground_state_energy(np.eye(3))


def test_vqe_energy():
    hamiltonian = np.diag([0.0, 1.0])
    parameters = np.zeros((1, 1, 2))
    assert vqe_energy(hamiltonian, parameters) == pytest.approx(0.0)


def test_vqe_finds_one_qubit_ground_state():
    # H = Z; ground state |1>, energy -1.
    hamiltonian = np.diag([1.0, -1.0])

    result = run_vqe(
        hamiltonian,
        layers=1,
        max_iterations=500,
        learning_rate=0.05,
        seed=7,
    )

    assert result["energy"] == pytest.approx(-1.0, abs=1e-5)
    assert result["energy"] >= result["exact_energy"] - 1e-9


def test_vqe_finds_two_qubit_product_ground_state():
    # H = Z tensor I + I tensor Z; ground energy -2.
    z = np.diag([1.0, -1.0])
    identity = np.eye(2)
    hamiltonian = np.kron(z, identity) + np.kron(identity, z)

    result = run_vqe(
        hamiltonian,
        layers=1,
        max_iterations=700,
        learning_rate=0.04,
        seed=12,
    )

    assert result["energy"] == pytest.approx(-2.0, abs=1e-4)


def test_vqe_history_is_finite():
    result = run_vqe(
        np.diag([1.0, -1.0]),
        max_iterations=20,
    )
    assert np.all(np.isfinite(result["history"]))


def test_vqe_rejects_invalid_layers():
    with pytest.raises(ValueError):
        run_vqe(np.eye(2), layers=0)


def test_vqe_rejects_invalid_iterations():
    with pytest.raises(ValueError):
        run_vqe(np.eye(2), max_iterations=0)


def test_vqe_rejects_invalid_learning_rate():
    with pytest.raises(ValueError):
        run_vqe(np.eye(2), learning_rate=0)


def test_vqe_result_contains_expected_fields():
    result = run_vqe(np.diag([1.0, -1.0]), max_iterations=5)

    expected = {
        "energy", "exact_energy", "energy_error",
        "parameters", "state", "history", "iterations",
        "converged", "number_of_qubits", "layers",
    }

    assert expected.issubset(result.keys())
