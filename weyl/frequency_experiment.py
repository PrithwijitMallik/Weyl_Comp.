
import numpy as np
import matplotlib.pyplot as plt

from weyl.dynamics.visualization import plot_frequency_response
from weyl.dynamics.ode import rk4_ode
from weyl.dynamics.driven_oscillator import driven_harmonic_oscillator

# Physical parameters
mass = 1.0
spring_constant = 4.0
damping = 0.2
force_amplitude = 1.0

# Driving frequencies to investigate
frequencies = np.linspace(1.0, 3.0, 101)

# Simulation time
time_points = np.linspace(0, 100, 10001)

print("Frequency | Numerical amplitude | Theoretical amplitude")
print("-------------------------------------------------------")

numerical_amplitudes = []
theoretical_amplitudes = []

# Perform the frequency sweep
for frequency in frequencies:

    solution = rk4_ode(
        lambda time, state: driven_harmonic_oscillator(
            time,
            state,
            mass=mass,
            spring_constant=spring_constant,
            damping=damping,
            force_amplitude=force_amplitude,
            driving_frequency=frequency
        ),
        [0.0, 0.0],
        time_points
    )

    # Numerical amplitude after the initial transient
    numerical_amplitude = np.max(
        np.abs(solution[8000:, 0])
    )

    # Theoretical steady-state amplitude
    theoretical_amplitude = force_amplitude / np.sqrt(
        (spring_constant - mass * frequency**2)**2
        + (damping * frequency)**2
    )

    # Store the calculated amplitudes
    numerical_amplitudes.append(numerical_amplitude)
    theoretical_amplitudes.append(theoretical_amplitude)

    print(
        f"{frequency:9.2f} | "
        f"{numerical_amplitude:19.6f} | "
        f"{theoretical_amplitude:21.6f}"
    )

# Identify the numerical resonance peak
peak_index = np.argmax(numerical_amplitudes)

print("\nResonance Results")
print("-----------------")
print("Peak frequency:",
      frequencies[peak_index], "rad/s")
print("Maximum amplitude:",
      numerical_amplitudes[peak_index])

print("\nNumber of frequency values:", len(frequencies))
print("Numerical amplitude count:", len(numerical_amplitudes))
print("Theoretical amplitude count:", len(theoretical_amplitudes))

# Plot numerical and theoretical frequency responses
fig = plot_frequency_response(
    frequencies,
    numerical_amplitudes,
    theoretical_amplitudes
)

plt.show()
