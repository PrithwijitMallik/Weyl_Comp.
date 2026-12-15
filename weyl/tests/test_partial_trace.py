
import numpy as np
import pytest

from weyl.quantum.partial_trace import (
    partial_trace,
    partial_trace_all_but,
    reduced_density_matrix,
)


def bell_state_density_matrix():
    state = np.array(
        [1, 0, 0, 1],
        dtype=complex,
    ) / np.sqrt(2)

    return np.outer(state, state.conj())


def test_bell_state_partial_trace_first_qubit():
    rho = bell_state_density_matrix()

    result = reduced_density_matrix(rho, (2, 2), 0)

    expected = np.eye(2, dtype=complex) / 2

    assert np.allclose(result, expected)


def test_bell_state_partial_trace_second_qubit():
    rho = bell_state_density_matrix()

    result = reduced_density_matrix(rho, (2, 2), 1)

    expected = np.eye(2, dtype=complex) / 2

    assert np.allclose(result, expected)


def test_partial_trace_preserves_trace():
    rho = bell_state_density_matrix()

    result = partial_trace(rho, (2, 2), (1,))

    assert np.isclose(np.trace(result), 1.0)


def test_partial_trace_preserves_hermiticity():
    rho = bell_state_density_matrix()

    result = partial_trace(rho, (2, 2), (0,))

    assert np.allclose(result, result.conj().T)


def test_partial_trace_is_positive_semidefinite():
    rho = bell_state_density_matrix()

    result = partial_trace(rho, (2, 2), (0,))

    assert np.all(np.linalg.eigvalsh(result) >= -1e-10)


def test_partial_trace_product_state():
    state_a = np.array([1, 0], dtype=complex)
    state_b = np.array([0, 1], dtype=complex)

    state = np.kron(state_a, state_b)
    rho = np.outer(state, state.conj())

    result = reduced_density_matrix(rho, (2, 2), 0)

    expected = np.outer(state_a, state_a.conj())

    assert np.allclose(result, expected)


def test_partial_trace_three_qubits():
    state = np.zeros(8, dtype=complex)
    state[0] = 1

    rho = np.outer(state, state.conj())

    result = partial_trace(rho, (2, 2, 2), (1, 2))

    expected = np.array(
        [[1, 0], [0, 0]],
        dtype=complex,
    )

    assert np.allclose(result, expected)


def test_partial_trace_nonadjacent_subsystems():
    dimensions = (2, 3, 2)

    state = np.zeros(12, dtype=complex)
    state[0] = 1

    rho = np.outer(state, state.conj())

    result = partial_trace(
        rho,
        dimensions,
        trace_out=(0, 2),
    )

    assert result.shape == (3, 3)

    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 0] = 1

    assert np.allclose(result, expected)


def test_arbitrary_subsystem_dimensions():
    dimensions = (2, 3)

    state = np.zeros(6, dtype=complex)
    state[0] = 1

    rho = np.outer(state, state.conj())

    result = reduced_density_matrix(rho, dimensions, 1)

    assert result.shape == (3, 3)

    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 0] = 1

    assert np.allclose(result, expected)


def test_partial_trace_all_but():
    rho = bell_state_density_matrix()

    result = partial_trace_all_but(
        rho,
        (2, 2),
        keep=(0,),
    )

    expected = np.eye(2, dtype=complex) / 2

    assert np.allclose(result, expected)


def test_keep_all_subsystems_returns_copy():
    rho = bell_state_density_matrix()

    result = partial_trace_all_but(
        rho,
        (2, 2),
        keep=(0, 1),
    )

    assert np.allclose(result, rho)
    assert result is not rho


def test_partial_trace_reordered_keep_indices():
    dimensions = (2, 3, 2)

    state = np.zeros(12, dtype=complex)
    state[0] = 1

    rho = np.outer(state, state.conj())

    result = partial_trace_all_but(
        rho,
        dimensions,
        keep=(2, 0),
    )

    assert result.shape == (4, 4)

    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1

    assert np.allclose(result, expected)


@pytest.mark.parametrize(
    "dimensions",
    [
        (),
        (2, 0),
        (2, -1),
        (2.5, 2),
        (True, 2),
        ("2", 2),
    ],
)
def test_invalid_subsystem_dimensions(dimensions):
    with pytest.raises(ValueError):
        partial_trace(
            np.eye(4) / 4,
            dimensions,
            (0,),
        )


def test_invalid_density_matrix_shape():
    with pytest.raises(ValueError):
        partial_trace(
            np.eye(2) / 2,
            (2, 2),
            (1,),
        )


def test_non_density_matrix_is_rejected():
    invalid = np.array(
        [[1, 2], [0, 1]],
        dtype=complex,
    )

    with pytest.raises(ValueError):
        partial_trace(
            invalid,
            (2,),
            (0,),
        )


@pytest.mark.parametrize(
    "trace_out",
    [
        (),
        (0, 0),
        (2,),
        (-1,),
        (1.5,),
        (True,),
    ],
)
def test_invalid_trace_out_indices(trace_out):
    rho = bell_state_density_matrix()

    with pytest.raises(ValueError):
        partial_trace(rho, (2, 2), trace_out)


def test_cannot_trace_out_every_subsystem():
    rho = bell_state_density_matrix()

    with pytest.raises(ValueError):
        partial_trace(rho, (2, 2), (0, 1))


def test_invalid_tolerance():
    rho = bell_state_density_matrix()

    for tolerance in (0, -1, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            partial_trace(
                rho,
                (2, 2),
                (1,),
                tolerance=tolerance,
            )


def test_partial_trace_mixed_state():
    rho = np.diag([0.1, 0.2, 0.3, 0.4]).astype(complex)

    result = reduced_density_matrix(rho, (2, 2), 0)

    expected = np.diag([0.3, 0.7]).astype(complex)

    assert np.allclose(result, expected)



def test_partial_trace_complex_coherences():
    state = np.array(
        [1, 1j, 0, 0],
        dtype=complex,
    ) / np.sqrt(2)

    rho = np.outer(state, state.conj())

    result = reduced_density_matrix(rho, (2, 2), 0)

    expected = np.array(
        [[1, 0], [0, 0]],
        dtype=complex,
    )

    assert np.allclose(result, expected)


def test_three_subsystem_reduction():
    dimensions = (2, 2, 2)

    state = np.zeros(8, dtype=complex)
    state[0] = 1 / np.sqrt(2)
    state[7] = 1 / np.sqrt(2)

    rho = np.outer(state, state.conj())

    result = reduced_density_matrix(
        rho,
        dimensions,
        subsystem=1,
    )

    expected = np.eye(2, dtype=complex) / 2

    assert np.allclose(result, expected)


def test_partial_trace_matches_direct_bell_calculation():
    rho = bell_state_density_matrix()

    expected = np.zeros((2, 2), dtype=complex)

    for i in range(2):
        for j in range(2):
            for k in range(2):
                expected[i, j] += rho[
                    i * 2 + k,
                    j * 2 + k,
                ]

    result = partial_trace(rho, (2, 2), (1,))

    assert np.allclose(result, expected)
