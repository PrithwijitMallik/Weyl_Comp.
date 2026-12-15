import numpy as np


PAULI_X = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

PAULI_Y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=complex)

PAULI_Z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)


def spin_operator(axis, hbar=1.0):
    """
    Return the spin-1/2 operator along x, y, or z.

    S = (hbar / 2) * sigma
    """

    if not np.isfinite(hbar) or hbar <= 0:
        raise ValueError("hbar must be positive and finite.")

    operators = {
        "x": PAULI_X,
        "y": PAULI_Y,
        "z": PAULI_Z
    }

    if axis not in operators:
        raise ValueError("Axis must be 'x', 'y', or 'z'.")

    return (hbar / 2) * operators[axis]


def spin_expectation(state, axis, hbar=1.0):
    """
    Calculate the expected spin component along an axis.
    """

    from weyl.quantum.operators import expectation_value

    operator = spin_operator(axis, hbar)

    return expectation_value(operator, state)