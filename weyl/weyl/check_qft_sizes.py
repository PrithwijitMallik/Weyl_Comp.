
import numpy as np

from weyl.quantum.computing.qft import (
    quantum_fourier_transform,
    build_qft_circuit,
)

from weyl.quantum.computing.simulator import simulate_circuit


for n in range(1, 6):
    dimension = 2 ** n

    circuit = build_qft_circuit(n)

    circuit_matrix = np.column_stack([
        simulate_circuit(
            circuit,
            np.eye(dimension, dtype=complex)[:, i]
        )
        for i in range(dimension)
    ])

    exact_matrix = quantum_fourier_transform(n)

    error = np.max(np.abs(circuit_matrix - exact_matrix))

    equivalent = np.allclose(
        circuit_matrix,
        exact_matrix,
        atol=1e-10
    )

    print(
        f"{n} qubits: error = {error:.3e}, "
        f"equivalent = {equivalent}"
    )
