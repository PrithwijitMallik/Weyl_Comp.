import numpy as np

from weyl.quantum.computing.quantum_arithmetic import (
    build_addition_unitary,
    build_subtraction_unitary,
    build_constant_addition_unitary,
    build_controlled_addition_unitary,
    build_controlled_subtraction_unitary,
    build_controlled_constant_addition_unitary,
    simulate_quantum_arithmetic,
)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def validate_unitary(matrix, name):
    identity = np.eye(matrix.shape[0], dtype=complex)
    check(
        np.allclose(matrix.conj().T @ matrix, identity),
        f"{name} is not unitary",
    )


def validate_arithmetic():
    experiments = 0

    for n in (1, 2, 3):
        modulus = 2**n

        # Ordinary addition: |a>|b> -> |a>|a+b mod 2^n>
        addition = build_addition_unitary(n)
        validate_unitary(addition, f"{n}-qubit addition")

        for a in range(modulus):
            for b in range(modulus):
                source = a * modulus + b
                target = a * modulus + ((a + b) % modulus)
                check(
                    np.argmax(np.abs(addition[:, source])) == target,
                    f"Addition failed for a={a}, b={b}, n={n}",
                )
                experiments += 1

        # Subtraction: |a>|b> -> |a>|b-a mod 2^n>
        subtraction = build_subtraction_unitary(n)
        validate_unitary(subtraction, f"{n}-qubit subtraction")

        for a in range(modulus):
            for b in range(modulus):
                source = a * modulus + b
                target = a * modulus + ((b - a) % modulus)
                check(
                    np.argmax(np.abs(subtraction[:, source])) == target,
                    f"Subtraction failed for a={a}, b={b}, n={n}",
                )
                experiments += 1

        # Constant addition
        for constant in range(modulus):
            matrix = build_constant_addition_unitary(n, constant)
            validate_unitary(matrix, "Constant addition")

            for b in range(modulus):
                check(
                    np.argmax(np.abs(matrix[:, b]))
                    == (b + constant) % modulus,
                    "Constant addition failed",
                )
                experiments += 1

        # Controlled addition and subtraction
        controlled_add = build_controlled_addition_unitary(n)
        controlled_sub = build_controlled_subtraction_unitary(n)

        validate_unitary(controlled_add, "Controlled addition")
        validate_unitary(controlled_sub, "Controlled subtraction")

        for control in (0, 1):
            for a in range(modulus):
                for b in range(modulus):
                    source = (control * modulus + a) * modulus + b

                    add_target = (
                        control * modulus + a
                    ) * modulus + (
                        (b + control * a) % modulus
                    )

                    sub_target = (
                        control * modulus + a
                    ) * modulus + (
                        (b - control * a) % modulus
                    )

                    check(
                        np.argmax(np.abs(controlled_add[:, source]))
                        == add_target,
                        "Controlled addition failed",
                    )

                    check(
                        np.argmax(np.abs(controlled_sub[:, source]))
                        == sub_target,
                        "Controlled subtraction failed",
                    )
                    experiments += 2

        # Controlled constant addition
        for constant in range(modulus):
            matrix = build_controlled_constant_addition_unitary(
                n, constant
            )
            validate_unitary(matrix, "Controlled constant addition")

            for control in (0, 1):
                for b in range(modulus):
                    source = control * modulus + b
                    target = control * modulus + (
                        (b + control * constant) % modulus
                    )

                    check(
                        np.argmax(np.abs(matrix[:, source])) == target,
                        "Controlled constant addition failed",
                    )
                    experiments += 1

    # Superposition: verify coherent controlled addition.
    initial = np.zeros(8, dtype=complex)
    initial[3] = 1 / np.sqrt(2)  # |0>|1>|1>
    initial[7] = 1 / np.sqrt(2)  # |1>|1>|1>

    result = simulate_quantum_arithmetic(
        1,
        "add",
        initial_state=initial,
        controlled=True,
    )

    expected = np.zeros(8, dtype=complex)
    expected[3] = 1 / np.sqrt(2)
    expected[6] = 1 / np.sqrt(2)

    check(
        np.allclose(result["state"], expected),
        "Controlled addition did not preserve the expected superposition",
    )

    check(
        np.isclose(np.linalg.norm(result["state"]), 1.0),
        "Output state is not normalized",
    )

    experiments += 2

    print("Quantum Arithmetic manual validation: PASSED")
    print(f"Experiments completed: {experiments}")
    print("Unitary checks: PASSED")
    print("Addition and subtraction: PASSED")
    print("Constant arithmetic: PASSED")
    print("Controlled arithmetic: PASSED")
    print("Superposition preservation: PASSED")


if __name__ == "__main__":
    validate_arithmetic()