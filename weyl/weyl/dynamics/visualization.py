import numpy as np
import matplotlib.pyplot as plt

def plot_oscillator(time_points, numerical_solution, omega= 2.0):
  
    """
    Compare numerical and analytical harmonic oscillator solutions.
    """

    numerical_position= numerical_solution[:,0]
    numerical_velocity= numerical_solution[:,1]

    analytical_position= np.cos(omega* time_points)
    analytical_velocity=  - omega* np.sin(omega* time_points)
    
    figures, axes= plt.subplots(2,1, figsize=(10,7))

    axes[0].plot(
        time_points,
        numerical_position,
        label="Numerical",
    )
    axes[0].plot(
        analytical_position,
        "--",
        label="Analytical",
    )
    axes[0].set_title("Position Comparison")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Position (m)")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(
         time_points,
         numerical_velocity,
         label="Numerical",
    )

    axes[1].plot(
        time_points,
        analytical_velocity,
        "--",
        label="Analytical",
    )
    axes[1].set_title("Velocity Comparison")
    axes[1].set_xlabel("Time(s)")
    axes[1].set_ylabel("Velocity (m/s)")
    axes[1].grid(True)
    axes[1].legend()

    figures.tight_layout ()
    plt.show()

def calculate_oscillator_error(time_points, numerical_solution, omega=2.0):
    """
    Calculate RMS errors in position and velocity.
    """
    analytical_position= np.cos(omega* time_points)
    analytical_velocity=  - omega* np.sin(omega* time_points)
    postion_error = np.sqrt(
        np.mean(
            (numerical_solution[:,0] - analytical_position)**2
        )
    )
    velocity_error= np.sqrt(
        np.mean(
            (numerical_solution[:,1] - analytical_velocity)**2
        )
    )
    return postion_error, velocity_error

import numpy as np



import numpy as np


def calculate_oscillator_energy(numerical_solution, mass=1.0, spring_constant=4.0):
    """
    Calculate the total mechanical energy of a harmonic oscillator.

    Parameters
    ----------
    numerical_solution : numpy.ndarray
        Array containing position and velocity at each time.
    mass : float
        Mass of the oscillator.
    spring_constant : float
        Spring constant.

    Returns
    -------
    numpy.ndarray
        Total mechanical energy at each time point.
    """

    numerical_solution = np.asarray(numerical_solution, dtype=float)

    if numerical_solution.ndim != 2 or numerical_solution.shape[1] != 2:
        raise ValueError("Solution must have two columns: position and velocity.")

    if not np.all(np.isfinite(numerical_solution)):
        raise ValueError("Solution must contain only finite values.")

    if mass <= 0 or spring_constant <= 0:
        raise ValueError("Mass and spring constant must be positive.")

    position = numerical_solution[:, 0]
    velocity = numerical_solution[:, 1]

    kinetic_energy = 0.5 * mass * velocity**2
    potential_energy = 0.5 * spring_constant * position**2

    return kinetic_energy + potential_energy


def plot_oscillator_energy(time_points, numerical_solution, mass=1.0, spring_constant=4.0):
    """
    Plot the total mechanical energy of a harmonic oscillator over time.
    """

    energy = calculate_oscillator_energy(
        numerical_solution,
        mass=mass,
        spring_constant=spring_constant
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(time_points, energy, label="Numerical energy")

    ax.axhline(
        y=energy[0],
        linestyle="--",
        label="Initial energy"
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Total mechanical energy")
    ax.set_title("Harmonic Oscillator: Energy Conservation")

    ax.legend()
    ax.grid(True)

    plt.tight_layout()

    return fig


def calculate_relative_energy_error(energy):
    """
    Calculate the relative energy error over time.

    Parameters
    ----------
    energy : numpy.ndarray
        Total mechanical energy at each time point.

    Returns
    -------
    numpy.ndarray
        Relative energy error at each time point.
    """

    energy = np.asarray(energy, dtype=float)

    if energy.ndim != 1 or energy.size == 0:
        raise ValueError("Energy must be a non-empty one-dimensional array.")

    if not np.all(np.isfinite(energy)):
        raise ValueError("Energy values must be finite.")

    initial_energy = energy[0]

    if initial_energy == 0:
        raise ValueError("Initial energy must not be zero.")

    return np.abs(energy - initial_energy) / abs(initial_energy)

def plot_energy_error_comparison(
    time_points,
    euler_solution,
    rk4_solution,
    mass=1.0,
    spring_constant=4.0
):
    """
    Compare relative energy errors of Euler and RK4.
    """
    euler_energy= calculate_oscillator_energy(
        euler_solution, mass, spring_constant
    )

    rk4_energy = calculate_oscillator_energy(
        rk4_solution, mass, spring_constant
    )
    euler_error= calculate_relative_energy_error(euler_energy)
    rk4_error=calculate_relative_energy_error(rk4_energy)

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(
        time_points,
        euler_error,
        label="Euler",
        linewidth=2
    )
    ax.plot(
        time_points,
        rk4_error,
        label="RK4",
        linewidth=2
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Relative Energy Error")
    ax.set_title("Energy Error Commparison: Euler VS RK4")

    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    return fig
def calculate_damped_oscillator_energy(
    numerical_solution,
    mass=1.0,
    spring_constant=4.0
):
   """
    Calculate mechanical energy for a damped oscillator.

    Energy = kinetic energy + potential energy.
    """
   if numerical_solution.ndim != 2 or numerical_solution.shape[1] !=2:
    raise ValueError("Solution must contain finite values.")
   if not np.all(np.isfinite(numerical_solution)):
       raise ValueError("Solution must contain finite values.")
   if mass <= 0 or spring_constant <=0:
       raise ValueError("Mass and spring constant must be positive.")
   position= numerical_solution[:,0]
   velocity= numerical_solution[:,1]

   energy=(
       0.5*mass*velocity**2 + 0.5*spring_constant*position**2
    )
   return energy

def plot_damped_oscillator_energy(
        time_points,
        numerical_solution,
        mass=1.0,
        spring_constant=4.0
):
    """ Plot the mechanical energy of damped oscilaltor over time."""
    energy = calculate_damped_oscillator_energy(
        numerical_solution,
        mass,
        spring_constant
    )
    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(
        time_points,
        energy,
        label="Mechanical Eergy"
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Mechanical Energy")
    ax.set_title("Energy Dissipation in a Damped Oscillator.")

    ax.grid(True)
    ax.legend()
    
    return fig

def plot_coupled_oscillators(time_points, numerical_solution): 
    """Plot the positions of two coupled harmonic oscillators."""
    import matplotlib.pyplot as plt
    numrical_solution= np.asarray(numerical_solution, dtype=float)
    if numerical_solution.ndim != 2 or numerical_solution.shape[1]!=4:
        raise ValueError("Solution must have four columns.")  
    if not np.all(np.isfinite(numerical_solution)):
        raise ValueError("SOlution must contain finite values.")
    fig, ax=plt.subplots(figsize=(10,5))
    ax.plot(
        time_points,
        numerical_solution[:,0],
        label="Mass 1"
    )
    ax.plot(
        time_points,
        numerical_solution[:, 2],
        label="Mass 2"
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Position")
    ax.set_title("Two Coupled Harmonic Oscillators")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    return fig

def calculate_coupled_oscillator_energy(
    numerical_solution,
    mass=1.00,
    spring_constant=4.00
):
   """
   Calculate total mechanical energy of two coupled oscillators"""
   numerical_solution=np.asarray(numerical_solution, dtype=float)

   if numerical_solution.ndim !=2 or numerical_solution.shape[1] !=4:
      raise ValueError("Solution must have four columns.")
   if not np.all(np.isfinite(numerical_solution)):
        raise ValueError("Solution must contain finite values.")

   if mass <=0 or spring_constant <=0:
        raise ValueError("Mass andspring constant must be positive.")
   x1=numerical_solution[:,0]    
   v1=numerical_solution[:,1]
   x2=numerical_solution[:,2]
   v2=numerical_solution[:,3]
   kinetic_energy= .5*mass*(v1**2+v2**2)
   potential_energy= (.5*spring_constant*x1**2+0.5*spring_constant*(x2-x1)**2+0.5*spring_constant*x2**2
   )
   return kinetic_energy + potential_energy

def plot_coupled_oscillator_energy(time_points, numerical_solution):
    """
    Plot total mechanical energy of two coupled oscillators.
    """

    import matplotlib.pyplot as plt

    energy = calculate_coupled_oscillator_energy(numerical_solution)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(time_points, energy, label="Total mechanical energy")

    ax.axhline(
        y=energy[0],
        linestyle="--",
        label="Initial energy"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Energy (J)")
    ax.set_title("Energy Conservation: Coupled Oscillators")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    return fig

def plot_coupled_oscillator_energy_error(time_points, numerical_solution):
    """
    Plot relative energy error over time.
    """

    import matplotlib.pyplot as plt

    energy = calculate_coupled_oscillator_energy(numerical_solution)

    if energy[0] == 0:
        raise ValueError("Initial energy must not be zero.")

    relative_error = np.abs(energy - energy[0]) / abs(energy[0])

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(time_points, relative_error)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Relative energy error")
    ax.set_title("Numerical Energy Error: Coupled Oscillators")
    ax.grid(True)

    fig.tight_layout()

    return fig

def plot_driven_oscillator(time_points, numerical_solution):
    """
    Plot position and velocity of a driven harmonic oscillator.
    """

    import matplotlib.pyplot as plt

    numerical_solution = np.asarray(numerical_solution, dtype=float)

    if numerical_solution.ndim != 2 or numerical_solution.shape[1] != 2:
        raise ValueError("Solution must have two columns.")

    if not np.all(np.isfinite(numerical_solution)):
        raise ValueError("Solution must contain finite values.")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(time_points, numerical_solution[:, 0])
    axes[0].set_ylabel("Position")
    axes[0].set_title("Driven Harmonic Oscillator")
    axes[0].grid(True)

    axes[1].plot(time_points, numerical_solution[:, 1])
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Velocity")
    axes[1].grid(True)

    fig.tight_layout()

    return fig

def plot_frequency_response(
    frequencies,
    numerical_amplitudes,
    theoretical_amplitudes
):
    """
    Plot numerical and theoretical frequency-response curves.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    frequencies = np.asarray(frequencies, dtype=float)
    numerical_amplitudes = np.asarray(
        numerical_amplitudes, dtype=float
    )
    theoretical_amplitudes = np.asarray(
        theoretical_amplitudes, dtype=float
    )

    if (
        frequencies.ndim != 1
        or numerical_amplitudes.ndim != 1
        or theoretical_amplitudes.ndim != 1
    ):
        raise ValueError("All inputs must be one-dimensional.")

    if not (
        len(frequencies)
        == len(numerical_amplitudes)
        == len(theoretical_amplitudes)
    ):
        raise ValueError("All inputs must have equal lengths.")

    if len(frequencies) < 2:
        raise ValueError("At least two frequency values are required.")

    if not (
        np.all(np.isfinite(frequencies))
        and np.all(np.isfinite(numerical_amplitudes))
        and np.all(np.isfinite(theoretical_amplitudes))
    ):
        raise ValueError("All inputs must contain finite values.")

    if (
        np.any(frequencies < 0)
        or np.any(numerical_amplitudes < 0)
        or np.any(theoretical_amplitudes < 0)
    ):
        raise ValueError("Frequencies and amplitudes cannot be negative.")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        frequencies,
        numerical_amplitudes,
        "o-",
        label="Numerical (RK4)"
    )

    ax.plot(
        frequencies,
        theoretical_amplitudes,
        "--",
        label="Theoretical"
    )

    ax.set_xlabel("Driving Angular Frequency (rad/s)")
    ax.set_ylabel("Steady-State Amplitude")
    ax.set_title("Driven Oscillator Frequency Response")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    return fig
