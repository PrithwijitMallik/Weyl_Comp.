def analyze_circuit(circuit):
    """
    Analyze the structure of a quantum circuit.

    Returns basic circuit statistics.
    """

    number_of_qubits = circuit.number_of_qubits

    total_gates = len(circuit.operations)

    single_qubit_gates = sum(
        1 for operation in circuit.operations
        if operation[0] == "single"
    )

    two_qubit_gates = sum(
        1 for operation in circuit.operations
        if operation[0] == "two"
    )

    return {
        "number_of_qubits": number_of_qubits,
        "total_gates": total_gates,
        "single_qubit_gates": single_qubit_gates,
        "two_qubit_gates": two_qubit_gates,
    }
def calculate_circuit_depth(circuit):
    """
    Calculate circuit depth using qubit-independent parallel layers.

    Gates sharing a qubit must be placed in separate layers.
    """

    qubit_layers = [0] * circuit.number_of_qubits

    for operation in circuit.operations:
        if operation[0] == "single":
            target_qubit = operation[2]
            layer = qubit_layers[target_qubit] + 1
            qubit_layers[target_qubit] = layer

        elif operation[0] == "two":
            first_qubit, second_qubit = operation[2]

            layer = max(
                qubit_layers[first_qubit],
                qubit_layers[second_qubit],
            ) + 1

            qubit_layers[first_qubit] = layer
            qubit_layers[second_qubit] = layer

        else:
            raise ValueError("Unknown circuit operation.")

    return max(qubit_layers, default=0)
def estimate_statevector_memory(number_of_qubits):
    """
    Estimate memory required to store a complex128 state vector.

    This estimates the state vector alone, excluding temporary
    arrays and other simulator overhead.
    """

    if (
        not isinstance(number_of_qubits, int)
        or isinstance(number_of_qubits, bool)
        or number_of_qubits < 1
    ):
        raise ValueError("Number of qubits must be a positive integer.")

    number_of_amplitudes = 2 ** number_of_qubits

    bytes_required = number_of_amplitudes * 16

    mebibytes = bytes_required / (1024 ** 2)
    gibibytes = bytes_required / (1024 ** 3)

    return {
        "number_of_qubits": number_of_qubits,
        "number_of_amplitudes": number_of_amplitudes,
        "bytes": bytes_required,
        "mebibytes": mebibytes,
        "gibibytes": gibibytes,
    }