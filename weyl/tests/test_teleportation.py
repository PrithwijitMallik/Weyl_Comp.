import numpy as np
import pytest

from weyl.quantum.computing.teleportation import (
    prepare_teleportation_state,
    prepare_bell_pair,
    apply_alice_operations,
    measure_alice_qubits,
    apply_bob_corrections,
    teleport_state,
)


def states_are_equivalent(state_a, state_b):
    """
    Compare two normalized pure states, ignoring global phase.
    """
    fidelity = abs(np.vdot(state_a, state_b)) ** 2
    return np.isclose(fidelity, 1.0)


def test_prepare_teleportation_state():
    input_state = np.array([1, 0], dtype=complex)

    result = prepare_teleportation_state(input_state)

    expected = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=complex)

    assert np.allclose(result, expected)
    assert np.isclose(np.linalg.norm(result), 1.0)


def test_prepare_bell_pair():
    input_state = np.array([1, 0], dtype=complex)

    state = prepare_teleportation_state(input_state)
    result = prepare_bell_pair(state)

    expected = np.array(
    [1, 0, 0, 1, 0, 0, 0, 0],
    dtype=complex,
) / np.sqrt(2)

    assert np.allclose(result, expected)


def test_alice_operations_preserve_normalization():
    input_state = np.array([1, 0], dtype=complex)

    state = prepare_teleportation_state(input_state)
    state = prepare_bell_pair(state)

    result = apply_alice_operations(state)

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_measure_alice_qubits_preserves_normalization():
    input_state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    state = prepare_teleportation_state(input_state)
    state = prepare_bell_pair(state)
    state = apply_alice_operations(state)

    result, measurement_bits = measure_alice_qubits(
        state,
        seed=42,
    )

    assert len(measurement_bits) == 2
    assert all(bit in (0, 1) for bit in measurement_bits)
    assert np.isclose(np.linalg.norm(result), 1.0)


@pytest.mark.parametrize(
    "measurement_bits",
    [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ],
)
def test_bob_corrections(measurement_bits):
    input_state = np.array([0.6, 0.8], dtype=complex)

    state = prepare_teleportation_state(input_state)
    state = prepare_bell_pair(state)
    state = apply_alice_operations(state)

    collapsed_state, _ = measure_alice_qubits(state, seed=42)

    # Apply the specified correction branch directly.
    corrected_state = apply_bob_corrections(
        collapsed_state,
        measurement_bits,
    )

    assert np.isclose(np.linalg.norm(corrected_state), 1.0)


@pytest.mark.parametrize(
    "input_state",
    [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
        np.array([1, 1], dtype=complex) / np.sqrt(2),
        np.array([1, 1j], dtype=complex) / np.sqrt(2),
        np.array([0.6, 0.8], dtype=complex),
    ],
)
def test_teleport_state(input_state):
    result, measurement_bits = teleport_state(
        input_state,
        seed=42,
    )

    assert states_are_equivalent(result, input_state)
    assert np.isclose(np.linalg.norm(result), 1.0)
    assert len(measurement_bits) == 2


def test_teleportation_rejects_invalid_state_dimension():
    with pytest.raises(ValueError):
        prepare_teleportation_state(np.array([1, 0, 0]))


def test_teleportation_rejects_unnormalized_state():
    with pytest.raises(ValueError):
        prepare_teleportation_state(np.array([1, 1]))


def test_teleportation_rejects_non_finite_state():
    with pytest.raises(ValueError):
        prepare_teleportation_state(
            np.array([1, np.nan], dtype=complex)
        )


def test_bob_rejects_invalid_measurement_bits():
    state = np.zeros(8, dtype=complex)
    state[0] = 1.0

    with pytest.raises(ValueError):
        apply_bob_corrections(state, (0, 2))

def test_all_teleportation_measurement_branches():
    input_state = np.array([0.6, 0.8], dtype=complex)

    initial_state = prepare_teleportation_state(input_state)
    bell_state = prepare_bell_pair(initial_state)
    alice_state = apply_alice_operations(bell_state)

    for first_bit in (0, 1):
        for second_bit in (0, 1):
            tensor_state = alice_state.reshape(2, 2, 2)

            bob_state = tensor_state[first_bit, second_bit, :].copy()

            probability = np.vdot(bob_state, bob_state).real
            assert probability > 0

            bob_state /= np.sqrt(probability)

            corrected_state = apply_bob_corrections(
                bob_state.reshape(1, 2),
                (first_bit, second_bit),
            )

def test_all_teleportation_measurement_branches():
    input_state = np.array([0.6, 0.8], dtype=complex)

    initial_state = prepare_teleportation_state(input_state)
    bell_state = prepare_bell_pair(initial_state)
    alice_state = apply_alice_operations(bell_state)

    for first_bit in (0, 1):
        for second_bit in (0, 1):
            tensor_state = alice_state.reshape(2, 2, 2)

            collapsed_state = np.zeros_like(tensor_state)
            collapsed_state[first_bit, second_bit, :] = (
                tensor_state[first_bit, second_bit, :]
            )

            probability = np.vdot(
                collapsed_state.flatten(),
                collapsed_state.flatten(),
            ).real

            assert probability > 0

            collapsed_state /= np.sqrt(probability)

            corrected_state = apply_bob_corrections(
                collapsed_state.flatten(),
                (first_bit, second_bit),
            )

            bob_state = corrected_state.reshape(2, 2, 2)[
                first_bit, second_bit, :
            ]

            assert states_are_equivalent(bob_state, input_state)