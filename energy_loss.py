# Import the required libraries
import numpy as np

# Create global variables 
PROTON_MASS = 938.27208943 # MeV
ELECTRON_MASS = 0.511 # MeV
K = 0.0307075 # MeV m^2/kg

# Create the class energy loss scattering
class EnergyLossScattering:
    """Calculate proton energy loss and multiple Coulomb scattering."""

    # Initialise the class for the the material and rng 
    def __init__(self, material, rng=None):
        self.material = material
        self.rng = np.random.default_rng() if rng is None else rng

    # Calculate the proton properties
    def proton_properties(self, T):
        """Calculate beta, gamma and momentum from kinetic energy (MeV)."""
        # Create an array of kinetic energies
        T = np.asarray(T, dtype=float)
        # Raise an error if the kinetic energy is negative
        if np.any(T < 0):
            raise ValueError("Kinetic energy cannot be negative.")
        
        # Calculate the beta, gamma and momentum for the proton
        E = T + PROTON_MASS
        gamma = E / PROTON_MASS
        beta = np.sqrt(T * (T + 2 * PROTON_MASS)) / E
        p = np.sqrt(T * (T + 2 * PROTON_MASS))
        return beta, gamma, p

    def stopping_power(self, T):
        """Calculate mean proton stopping power in MeV/m."""
        # Get beta and gamma using the proton properties method
        beta, gamma, _ = self.proton_properties(T)
        # Raise error if the kinetic energy is negative
        if np.any(beta <= 0):
            raise ValueError("Stopping power requires T > 0.")

        # Step by step calculate the mean proton stopping power
        mass_ratio = ELECTRON_MASS / PROTON_MASS
        T_max = (2 * ELECTRON_MASS * beta**2 * gamma**2 / (1 + 2 * gamma * mass_ratio + mass_ratio**2))
        log_argument = (2 * ELECTRON_MASS * beta**2 * gamma**2 * T_max / self.material["I"]**2)
        S = (K * self.material["rho"] * self.material["Z_over_A"] / beta**2 * (0.5 * np.log(log_argument) - beta**2))
        return S

    def energy_loss(self, T, step_length, cutoff=0.1):
        """Return updated kinetic energy and deposited energy in MeV."""
        # Define the kinetic energy array and the step length
        T = np.asarray(T, dtype=float)
        step_length = np.asarray(step_length, dtype=float)
        # Raise an error if the erengy or step length is negative
        if np.any(T < 0) or np.any(step_length < 0):
            raise ValueError("Energy and step length must be non-negative.")
        # Make sure the energy and step length arrays have matching shapes
        # This is done using np.broadcast_arrays
        T, step_length = np.broadcast_arrays(T, step_length)
        # Create an array to store how much energy each proton deposits
        deposited = np.zeros_like(T)
        # Identify protons that have energy and are travelling a positive distance
        moving = (T > 0) & (step_length > 0)
        # Calculate the energy deposited by protons that are moving
        if np.any(moving):
            # Calculate the stopping power for each proton
            # Use the cutoff to avoid calculating at energies that are too low
            stopping = self.stopping_power(np.maximum(T[moving], cutoff))
            # Calculate energy loss = stopping power x distance travelled
            # Make sure a proton cannot lose more energy than it initially has
            deposited[moving] = np.clip(stopping * step_length[moving], 0, T[moving])

        # Calculate the remaining energy, stopped protons and depositied
        T_new = T - deposited
        stopped = moving & (T_new <= cutoff)
        deposited = np.where(stopped, T, deposited)
        # Set energy of stopped protons
        T_new = np.where(stopped, 0.0, T_new)
        return T_new, deposited

    def scattering_width(self, T, step_length):
        """Calculate projected RMS scattering angle in radians."""
        # Have an array of kinetic energies and step lengths
        T = np.asarray(T, dtype=float)
        step_length = np.asarray(step_length, dtype=float)
        # Raise an error if energy or step length are negative
        if np.any(T < 0) or np.any(step_length < 0):
            raise ValueError("Energy and step length must be non-negative.")
        # Make sure the energy and step length arrays have matching shapes
        # This is done using np.broadcast_arrays
        T, step_length = np.broadcast_arrays(T, step_length)

        # Define theta0 and moving
        theta0 = np.zeros_like(T)
        # Stores as a Bolean - True or False
        moving = (T > 0) & (step_length > 0)
        # Calculate for if any are moving
        if np.any(moving):
            beta, _, p = self.proton_properties(T[moving])
            theta0[moving] = (13.6 / (beta * p) * np.sqrt(step_length[moving] / self.material["X0"]))
        return theta0

    def scatter_direction(self, direction, theta0):
        """Apply random small-angle scattering to proton directions."""
        # Create an array of directions
        direction = np.asarray(direction, dtype=float)
        # Check whether a single direction or multiple directions have been provided
        single = direction.ndim == 1

        # Convert the direction into a 2D array so the same calculations
        # can be performed for one proton or many protons
        directions = np.atleast_2d(direction).copy()

        # Normalise the direction vectors so they have a length of 1
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        # Count how many protons are being simulated
        n = len(directions)
        # Create reference vectors pointing along the z-axis
        reference = np.zeros_like(directions)
        reference[:, 2] = 1.0
        # If a proton is travelling almost parallel to the z-axis,
        # use the x-axis as the reference instead
        parallel = np.abs(directions[:, 2]) > 0.9
        reference[parallel] = [1.0, 0.0, 0.0]

        # Calculate two perpendicular vectors to the original direction
        # These define the directions in which the proton can scatter
        e1 = np.cross(directions, reference)
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(directions, e1)

        # Make sure the scattering angle is available for each proton
        theta0 = np.broadcast_to(theta0, (n,))
        # Generate random scattering angles in two perpendicular directions
        # The normal distribution represents the random nature of scattering
        theta_1 = self.rng.normal(0, 1, n) * theta0
        theta_2 = self.rng.normal(0, 1, n) * theta0

        # Apply the random scattering angles to the original directions
        new_directions = directions + theta_1[:, None] * e1 + theta_2[:, None] * e2
        # Normalise the new direction vectors so they have a length of 1
        new_directions /= np.linalg.norm(new_directions, axis=1, keepdims=True)

        # Return a single direction if only one proton was provided,
        # otherwise return the directions of all protons
        return new_directions[0] if single else new_directions

    def apply_interactions(self, T, direction, step_length):
        """Apply energy loss and scattering over one material step."""
        # Call the prior functions to apply the interactions
        theta0 = self.scattering_width(T, step_length)
        new_direction = self.scatter_direction(direction, theta0)
        T_new, deposited = self.energy_loss(T, step_length)
        return T_new, new_direction, deposited

