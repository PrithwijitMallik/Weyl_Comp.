
import numpy as np
import pytest

from weyl.quantum.computing.quantum_arithmetic import (
    build_addition_unitary,
    build_subtraction_unitary,
    build_constant_addition_unitary,
    build_controlled_addition_unitary,
    build_controlled_subtraction_unitary,
    build_controlled_constant_addition_unitary,
    build_quantum_arithmetic_circuit,
    simulate_quantum_arithmetic,
)

from weyl.quantum.computing.simulator import simulate_circuit


def basis_state(index, number_of_qubits):
    state = np.zeros(2 ** number_of_qubits, dtype=complex)
    state[index] = 1.0
    return state


def test_addition_unitary_is_unitary():
    unitary = build_addition_unitary(2)

    assert np.allclose(
        unitary.conj().T @ unitary,
        np.eye(16),
    )


def test_subtraction_unitary_is_unitary():
    unitary = build_subtraction_unitary(2)

    assert np.allclose(
        unitary.conj().T @ unitary,
        np.eye(16),
    )


def test_addition_preserves_first_operand():
    n = 2
    a, b = 2, 1

    initial = basis_state((a << n) | b, 2 * n)

    result = simulate_quantum_arithmetic(
        n,
        "add",
        initial_state=initial,
    )

    expected_index = (a << n) | ((a + b) % (2 ** n))

    assert np.argmax(np.abs(result["state"])) == expected_index


def test_subtraction_preserves_first_operand():
    n = 2
    a, b = 3, 1

    initial = basis_state((a << n) | b, 2 * n)

    result = simulate_quantum_arithmetic(
        n,
        "subtract",
        initial_state=initial,
    )

    expected_index = (a << n) | ((b - a) % (2 ** n))

    assert np.argmax(np.abs(result["state"])) == expected_index


def test_addition_overflow_wraps_modularly():
    n = 2
    a, b = 3, 2

    initial = basis_state((a << n) | b, 2 * n)

    result = simulate_quantum_arithmetic(
        n,
        "add",
        initial_state=initial,
    )

    expected_index = (a << n) | ((a + b) % 4)

    assert np.argmax(np.abs(result["state"])) == expected_index


def test_subtraction_underflow_wraps_modularly():
    n = 2
    a, b = 3, 1

    initial = basis_state((a << n) | b, 2 * n)

    result = simulate_quantum_arithmetic(
        n,
        "subtract",
        initial_state=initial,
    )

    expected_index = (a << n) | ((b - a) % 4)

    assert np.argmax(np.abs(result["state"])) == expected_index


def test_constant_addition():
    n = 3
    b = 5
    constant = 3

    initial = basis_state(b, n)

    result = simulate_quantum_arithmetic(
        n,
        "constant_add",
        initial_state=initial,
        constant=constant,
    )

    assert np.argmax(np.abs(result["state"])) == (b + constant) % 8


def test_negative_constant_addition():
    n = 3
    b = 1
    constant = -3

    initial = basis_state(b, n)

    result = simulate_quantum_arithmetic(
        n,
        "constant_add",
        initial_state=initial,
        constant=constant,
    )

    assert np.argmax(np.abs(result["state"])) == (b + constant) % 8


def test_controlled_addition_active():
    n = 2
    control = 1
    a, b = 2, 1

    index = (control << (2 * n)) | (a << n) | b
    initial = basis_state(index, 2 * n + 1)

    result = simulate_quantum_arithmetic(
        n,
        "add",
        initial_state=initial,
        controlled=True,
    )

    expected = (
        (control << (2 * n))
        | (a << n)
        | ((a + b) % 4)
    )

    assert np.argmax(np.abs(result["state"])) == expected


def test_controlled_addition_inactive():
    n = 2
    control = 0
    a, b = 2, 1

    index = (control << (2 * n)) | (a << n) | b
    initial = basis_state(index, 2 * n + 1)

    result = simulate_quantum_arithmetic(
        n,
        "add",
        initial_state=initial,
        controlled=True,
    )

    assert np.argmax(np.abs(result["state"])) == index


def test_controlled_subtraction():
    n = 2
    control = 1
    a, b = 3, 1

    index = (control << (2 * n)) | (a << n) | b
    initial = basis_state(index, 2 * n + 1)

    result = simulate_quantum_arithmetic(
        n,
        "subtract",
        initial_state=initial,
        controlled=True,
    )

    expected = (
        (control << (2 * n))
        | (a << n)
        | ((b - a) % 4)
    )

    assert np.argmax(np.abs(result["state"])) == expected


def test_controlled_constant_addition():
    n = 2
    control = 1
    b = 2
    constant = 3

    index = (control << n) | b
    initial = basis_state(index, n + 1)

    result = simulate_quantum_arithmetic(
        n,
        "constant_add",
        initial_state=initial,
        constant=constant,
        controlled=True,
    )

    expected = (control << n) | ((b + constant) % 4)

    assert np.argmax(np.abs(result["state"])) == expected


def test_controlled_constant_addition_inactive():
    n = 2
    control = 0
    b = 2

    index = (control << n) | b
    initial = basis_state(index, n + 1)

    result = simulate_quantum_arithmetic(
        n,
        "constant_add",
        initial_state=initial,
        constant=3,
        controlled=True,
    )

    assert np.argmax(np.abs(result["state"])) == index


def test_addition_and_subtraction_are_inverses():
    addition = build_addition_unitary(2)
    subtraction = build_subtraction_unitary(2)

    assert np.allclose(
        subtraction @ addition,
        np.eye(16),
    )


def test_constant_addition_and_inverse():
    addition = build_constant_addition_unitary(3, 3)
    subtraction = build_constant_addition_unitary(3, -3)

    assert np.allclose(
        subtraction @ addition,
        np.eye(8),
    )


def test_superposition_addition():
    n = 2

    initial = np.zeros(16, dtype=complex)
    initial[1] = 1 / np.sqrt(2)
    initial[6] = 1 / np.sqrt(2)

    result = simulate_quantum_arithmetic(
        n,
        "add",
        initial_state=initial,
    )

    expected = np.zeros(16, dtype=complex)

    # |00>|01> -> |00>|01>
    expected[1] = 1 / np.sqrt(2)

    # |01>|10> -> |01>|11>
    expected[7] = 1 / np.sqrt(2)

    assert np.allclose(result["state"], expected)

def test_superposition_controlled_addition():
    n = 1

    initial = np.zeros(8, dtype=complex)

    # |0>|1>|1> and |1>|1>|1>
    initial[3] = 1 / np.sqrt(2)
    initial[7] = 1 / np.sqrt(2)

    result = simulate_quantum_arithmetic(
        n,
        "add",
        initial_state=initial,
        controlled=True,
    )

    expected = np.zeros(8, dtype=complex)

    # Control is zero: |0>|1>|1> remains unchanged.
    expected[3] = 1 / np.sqrt(2)

    # Control is one: |1>|1>|1> -> |1>|1>|0>.
    expected[6] = 1 / np.sqrt(2)

    assert np.allclose(result["state"], expected)

def test_arithmetic_preserves_norm():
    rng = np.random.default_rng(42)

    state = (
        rng.normal(size=16)
        + 1j * rng.normal(size=16)
    )

    state /= np.linalg.norm(state)

    result = simulate_quantum_arithmetic(
        2,
        "add",
        initial_state=state,
    )

    assert np.linalg.norm(result["state"]) == pytest.approx(1.0)


def test_circuit_has_expected_qubit_count():
    circuit = build_quantum_arithmetic_circuit(3, "add")

    assert circuit.number_of_qubits == 6


def test_controlled_circuit_has_expected_qubit_count():
    circuit = build_quantum_arithmetic_circuit(
        3,
        "add",
        controlled=True,
    )

    assert circuit.number_of_qubits == 7


def test_constant_circuit_has_expected_qubit_count():
    circuit = build_quantum_arithmetic_circuit(
        3,
        "constant_add",
        constant=2,
    )

    assert circuit.number_of_qubits == 3


def test_circuit_runs_through_existing_simulator():
    circuit = build_quantum_arithmetic_circuit(2, "add")

    initial = basis_state(6, 4)

    result = simulate_circuit(circuit, initial)

    assert np.argmax(np.abs(result)) == 7


def test_invalid_qubit_count():
    with pytest.raises(ValueError):
        build_addition_unitary(0)


def test_invalid_constant():
    with pytest.raises(ValueError):
        build_constant_addition_unitary(2, 1.5)


def test_invalid_operation():
    with pytest.raises(ValueError):
        build_quantum_arithmetic_circuit(2, "multiply")


def test_invalid_initial_state():
    with pytest.raises(ValueError):
        simulate_quantum_arithmetic(
            2,
            "add",
            initial_state=np.array([1, 1]),
        )
