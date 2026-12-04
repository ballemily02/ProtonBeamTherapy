# Import required libraries and classes
import numpy as np
from material import Material, PhysicsError
from particle_class import ProtonBeam

class RangeShifter:
    """
    Represent a material slab used to reduce the kinetic energy
    and increase the angular spread of a proton beam.

    Assumptions:
    - Constant stopping power through the material.
    - Highland approximation for multiple Coulomb scattering.
    - Gaussian angular scattering in two independent transverse planes.
    - Small-angle approximation for direction updates.
    """
    # Set the proton rest energy to use as a global variable
    PROTON_REST_ENERGY = 938.272  # MeV

    def __init__(self, particle, material, physical_thickness, rng=None):
        # Store the particle and material
        self.particle = particle
        self.material = material
        # Store the thickness as a number
        physical_thickness = float(physical_thickness)
        # Check that the thickness is not negative
        if physical_thickness < 0:
            raise ValueError("Thickness cannot be negative.")
        self.physical_thickness = physical_thickness

        # Random number generator - use the one given 
        self.rng = rng if rng is not None else np.random.default_rng()

        # Store calculated quantities - set as None before calculations
        self.water_equivalent_thickness = None
        self.energy_loss = None
        self.exit_energy = None
        self.momentum = None
        self.beta = None
        self.scattering_sigma = None

    # Water equivalent thickness calculatioon
    def calculate_wet(self):
        """Calculate water-equivalent thickness."""
        # Check that it is a material
        if not isinstance(self.material, Material):
            raise TypeError("material must be a Material instance.")
        # Calculate the water equivalent thickness
        self.water_equivalent_thickness = (self.material.water_equivalent_thickness(
                self.physical_thickness,
                T=max(self.particle.E, 1.0),))
        return self.water_equivalent_thickness

    # Calculate energy after the shifter element
    def energy_after_shifter(self):
        """
        Calculate exit kinetic energy.
        Uses CSDA (Continuous Slowing Down Approximation) ranges to find the energy whose 
        remaining range equals the initial range minus the PMMA slab thickness.
        CSDA range is the total distance that a particle would travel before stopping, 
        assuming continuous energy loss.
        """
        # Check that the material is in the Material class
        if not isinstance(self.material, Material):
            raise TypeError("material must be a Material instance.")
        
        # Get the proton's initial kinetic energy
        initial_energy = float(self.particle.E)
        # Check that the energy is not negative
        if initial_energy < 0:
            raise ValueError("Particle energy cannot be negative.")

        # Handle the edge case where the initial energy is 0
        if initial_energy == 0:
            self.energy_loss = 0.0
            self.exit_energy = 0.0
            return self.exit_energy

        # Calulate the range using the csda range, if not possible return an error
        try:
            initial_range = self.material.csda_range(initial_energy)
        except PhysicsError as error:
            raise PhysicsError(
                f"Cannot calculate the initial range in {self.material.name}: "
                f"{error}"
            ) from error

        # If the physical thickness is greater or equal to the initial range
        # The energy loses all energy
        if self.physical_thickness >= initial_range:
            self.energy_loss = initial_energy
            self.exit_energy = 0.0
            return self.exit_energy

        # Calulate the target range, and low and high
        target_range = initial_range - self.physical_thickness
        low = max(2.0, 1.5 * self.material.min_valid_energy())
        high = initial_energy

        # Loop through the values
        for _ in range(60):
            midpoint = 0.5 * (low + high)
            midpoint_range = self.material.csda_range(midpoint)
            if midpoint_range > target_range:
                high = midpoint
            else:
                low = midpoint

        # Calculate the exit energy and energy loss
        self.exit_energy = 0.5 * (low + high)
        self.energy_loss = initial_energy - self.exit_energy
        return self.exit_energy

    # Relitiviistic momentum
    def calculate_momentum(self, energy):
        """
        Calculate relativistic momentum.

        Input: kinetic energy in MeV.
        Output: momentum in MeV/c.
        """
        # Check that the energy is finite and positive
        if not np.isfinite(energy) or energy < 0:
            raise ValueError("Energy must be finite and non-negative.")
        # Calculate the momentum of the proton and return
        self.momentum = np.sqrt(energy * (energy + 2 * self.PROTON_REST_ENERGY))
        return self.momentum

    # Relitivistic momentum
    def calculate_beta(self, energy):
        """
        Calculate beta = v/c.
        """
        # Check that the energy is finite and positive
        if not np.isfinite(energy) or energy < 0:
            raise ValueError("Energy must be finite and non-negative.")

        # Calculate the momentum
        pc = self.calculate_momentum(energy)
        # Calculate beta
        self.beta = pc / (energy + self.PROTON_REST_ENERGY)
        return self.beta

    # Scattering angle
    def calculate_scattering_angle(self, energy):
        """
        Calculate the projected RMS scattering angle using
        the Highland approximation.

        Returns sigma_theta in radians.
        """
        # Check that the material used is a material in the Material class
        if not isinstance(self.material, Material):
            raise TypeError("material must be a Material instance.")
        # Check tjhat the radiation length is positive and finite
        radiation_length = self.material.X0
        if (
            not np.isfinite(radiation_length)
            or radiation_length <= 0
        ):
            raise ValueError(
                "Radiation length must be positive and finite."
            )

        # Check that the energy is non negative and finite
        if not np.isfinite(energy) or energy < 0:
            raise ValueError(
                "Energy must be finite and non-negative."
            )

        # No scattering for zero energy or zero thickness
        if energy == 0 or self.physical_thickness == 0:
            self.scattering_sigma = 0.0
            return self.scattering_sigma

        # Fraction of radiation length traversed
        thickness_ratio = (
            self.physical_thickness / radiation_length
        )

        # Relativistic properties
        pc = self.calculate_momentum(energy)
        beta = self.calculate_beta(energy)

        # Highland correction
        # Standard correction is generally used for thickness ratios above approximately 1e-3.
        if thickness_ratio >= 1e-3:
            correction = (
                1 + 0.038 * np.log(thickness_ratio)
            )
        else:
            correction = 1.0

        # Projected RMS scattering angle
        self.scattering_sigma = (
            13.6 / (beta * pc)
            * np.sqrt(thickness_ratio)
            * correction
        )

        return self.scattering_sigma

    # Update the proton's direction after scattering
    def update_proton_direction(self, theta_x, theta_y):
        """
        Add the angular scattering deviations to the proton.
        Angles are measured in radians.
        """

        # Check that the particle is a ProtonBeam object (made using the poton beam class)
        if not isinstance(self.particle, ProtonBeam):
            raise TypeError("particle must be a ProtonBeam instance.")

        # Check that both scattering angles are valid numbers
        if not np.isfinite(theta_x) or not np.isfinite(theta_y):
            raise ValueError("Angular deviations must be finite.")

        # Update the scattering angle in the x direction
        # np.hypot calculates the combined magnitude of two values
        self.particle.x_theta_deviation = np.hypot(
            self.particle.x_theta_deviation,
            theta_x
        )

        # Update the scattering angle in the y direction
        self.particle.y_theta_deviation = np.hypot(
            self.particle.y_theta_deviation,
            theta_y
        )

    # Apply range shifter
    def apply_shifter(self):
        """
        Apply the range shifter to the proton.

        1. Calculate energy loss.
        2. Calculate effective energy.
        3. Calculate scattering RMS.
        4. Sample independent angular deviations.
        5. Update direction and energy.
        """
        # Creck that the protn beam was created using our class
        if not isinstance(self.particle, ProtonBeam):
            raise TypeError("particle must be a ProtonBeam instance.")

        initial_energy = self.particle.E

        # Calculate energy after the shifter
        exit_energy = self.energy_after_shifter()

        # Proton stops inside the shifter - everything will be 0
        if exit_energy <= 0:
            self.particle.E = 0.0
            self.calculate_momentum(0.0)
            self.calculate_beta(0.0)
            self.scattering_sigma = 0.0
            return self.particle

        # Effective energy for scattering
        effective_energy = (initial_energy + exit_energy) / 2
        # Calculate projected RMS scattering angle
        sigma_theta = self.calculate_scattering_angle(effective_energy)

        # Sample independent scattering in each plane
        theta_x = self.rng.normal(loc=0.0, scale=sigma_theta)
        theta_y = self.rng.normal(loc=0.0, scale=sigma_theta)

        # Update proton direction
        self.update_proton_direction(theta_x, theta_y)

        # Update proton energy
        self.particle.E = exit_energy

        # Update relativistic properties
        self.calculate_momentum(exit_energy)
        self.calculate_beta(exit_energy)

        # Return the particle
        return self.particle
