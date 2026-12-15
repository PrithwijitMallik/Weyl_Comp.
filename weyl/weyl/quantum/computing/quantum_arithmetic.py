
import numpy as np

from .circuits import QuantumCircuit


def _validate_qubit_count(number_of_qubits):
    if (
        not isinstance(number_of_qubits, (int, np.integer))
        or isinstance(number_of_qubits, (bool, np.bool_))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")


def _validate_constant(constant):
    if (
        not isinstance(constant, (int, np.integer))
        or isinstance(constant, (bool, np.bool_))
    ):
        raise ValueError("constant must be an integer.")


def _build_arithmetic_unitary(
    number_of_qubits,
    operation,
    constant=0,
    controlled=False,
):
    """
    Construct a reversible modular arithmetic permutation matrix.

    Qubit ordering:
      Addition/subtraction:
        |a-register>|b-register>

      Controlled addition/subtraction:
        |control>|a-register>|b-register>

      Constant addition:
        |b-register>

      Controlled constant addition:
        |control>|b-register>

    Qubit 0 is the most significant qubit.
    """

    _validate_qubit_count(number_of_qubits)
    _validate_constant(constant)

    if not isinstance(controlled, bool):
        raise ValueError("controlled must be a boolean.")

    if operation not in ("add", "subtract", "constant_add"):
        raise ValueError("Unsupported arithmetic operation.")

    n = int(number_of_qubits)

    if operation in ("add", "subtract"):
        payload_qubits = 2 * n
    else:
        payload_qubits = n

    total_qubits = payload_qubits + int(controlled)
    dimension = 2 ** total_qubits
    register_mask = (1 << n) - 1
    payload_mask = (1 << payload_qubits) - 1

    unitary = np.zeros(
        (dimension, dimension),
        dtype=complex,
    )

    for source in range(dimension):
        if controlled:
            control = source >> payload_qubits
            payload = source & payload_mask
        else:
            control = 1
            payload = source

        transformed = payload

        if control:
            if operation == "add":
                a = payload >> n
                b = payload & register_mask

                transformed = (
                    (a << n) | ((a + b) & register_mask)
                )

            elif operation == "subtract":
                a = payload >> n
                b = payload & register_mask

                transformed = (
                    (a << n) | ((b - a) & register_mask)
                )

            elif operation == "constant_add":
                transformed = (payload + constant) & register_mask

        destination = (
            (control << payload_qubits) | transformed
            if controlled
            else transformed
        )

        unitary[destination, source] = 1.0

    return unitary


def build_addition_unitary(number_of_qubits):
    """
    Build the reversible operation:

    |a>|b> -> |a>|(a+b) mod 2**n>
    """

    return _build_arithmetic_unitary(
        number_of_qubits,
        "add",
    )


def build_subtraction_unitary(number_of_qubits):
    """
    Build the reversible operation:

    |a>|b> -> |a>|(b-a) mod 2**n>
    """

    return _build_arithmetic_unitary(
        number_of_qubits,
        "subtract",
    )


def build_constant_addition_unitary(number_of_qubits, constant):
    """
    Build the reversible operation:

    |b> -> |(b+constant) mod 2**n>
    """

    return _build_arithmetic_unitary(
        number_of_qubits,
        "constant_add",
        constant=constant,
    )


def build_controlled_addition_unitary(number_of_qubits):
    """
    Build controlled modular addition:

    |c>|a>|b> -> |c>|a>|(b+c*a) mod 2**n>
    """

    return _build_arithmetic_unitary(
        number_of_qubits,
        "add",
        controlled=True,
    )


def build_controlled_subtraction_unitary(number_of_qubits):
    """
    Build controlled modular subtraction:

    |c>|a>|b> -> |c>|a>|(b-c*a) mod 2**n>
    """

    return _build_arithmetic_unitary(
        number_of_qubits,
        "subtract",
        controlled=True,
    )


def build_controlled_constant_addition_unitary(
    number_of_qubits,
    constant,
):
    """
    Build controlled constant addition:

    |c>|b> -> |c>|(b+c*constant) mod 2**n>
    """

    return _build_arithmetic_unitary(
        number_of_qubits,
        "constant_add",
        constant=constant,
        controlled=True,
    )


def build_quantum_arithmetic_circuit(
    number_of_qubits,
    operation="add",
    constant=0,
    controlled=False,
):
    """
    Construct a quantum arithmetic circuit.

    Supported operations:
      add
      subtract
      constant_add

    The complete arithmetic unitary is represented as one
    multi-qubit operation.
    """

    _validate_qubit_count(number_of_qubits)
    _validate_constant(constant)

    if not isinstance(controlled, bool):
        raise ValueError("controlled must be a boolean.")

    n = int(number_of_qubits)

    if operation not in ("add", "subtract", "constant_add"):
        raise ValueError("Unsupported arithmetic operation.")

    unitary = _build_arithmetic_unitary(
        n,
        operation,
        constant=constant,
        controlled=controlled,
    )

    payload_qubits = 2 * n if operation in ("add", "subtract") else n
    total_qubits = payload_qubits + int(controlled)

    circuit = QuantumCircuit(total_qubits)

    target_qubits = tuple(range(total_qubits))

    if total_qubits == 1:
        circuit.add_single_qubit_gate(
            unitary,
            0,
        )
    elif total_qubits == 2:
        circuit.add_two_qubit_gate(
            unitary,
            target_qubits,
        )
    else:
        circuit.add_multi_qubit_gate(
            unitary,
            target_qubits,
        )

    return circuit


def simulate_quantum_arithmetic(
    number_of_qubits,
    operation="add",
    initial_state=None,
    constant=0,
    controlled=False,
):
    """
    Simulate reversible quantum arithmetic.

    If initial_state is omitted, the simulator starts in |0...0>.
    """

    from .simulator import simulate_circuit

    circuit = build_quantum_arithmetic_circuit(
        number_of_qubits,
        operation=operation,
        constant=constant,
        controlled=controlled,
    )

    prepared_state = simulate_circuit(
        circuit,
        initial_state=initial_state,
    )

    unitary = circuit.operations[0][1]

    return {
        "state": prepared_state,
        "circuit": circuit,
        "unitary": unitary.copy(),
        "number_of_qubits": int(number_of_qubits),
        "operation": operation,
        "constant": constant,
        "controlled": controlled,
    }
