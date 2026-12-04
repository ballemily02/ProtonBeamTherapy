from particle_class import ProtonBeam
import numpy as np

class Aperture:
    """
    Create a restraint on the proton beam (shape the beam to a specific shape)- 
    works with circular and rectangular apertures.
    """

    # Initaialise the class
    def __init__(self, shape, dimensions, position):
        # Shape must be a string - error check
        if not isinstance(shape, str):
            raise TypeError("Shape must be a string.")
        # Change to lower case - edge case
        self.shape = shape.lower()
        # Raise an error if the shape is not supported
        if self.shape not in ("circular", "rectangular"):
            raise ValueError("Shape must be 'circular' or 'rectangular'.")
        # Position
        self.position = np.asarray(position, dtype=float)
        # Check position shape is (x, y, z) as expected
        if self.position.shape != (3,):
            raise ValueError("Aperture position must have shape (3,).")
        # Check aperture positions are finite
        if not np.all(np.isfinite(self.position)):
            raise ValueError("Aperture position must contain finite values.")
        # Dimensions
        if self.shape == "circular":
            radius = float(dimensions)
            # Check radius is allowed, else raise an error
            if not np.isfinite(radius) or radius < 0:
                raise ValueError("Radius must be finite and non-negative.")
            self.dimensions = radius
        else:
            dimensions = np.asarray(dimensions, dtype=float)
            # Check dimensions are allowed and in the correct shape
            if dimensions.shape != (2,):
                raise ValueError("Rectangular aperture requires width and height.")
            if (not np.all(np.isfinite(dimensions)) or np.any(dimensions < 0)):
                raise ValueError("Width and height must be finite and non-negative.")
            self.dimensions = tuple(dimensions)

        # Create integer counters for:
        # - The particles that have passed through the aperture
        # - Particles blocked by the aperture
        # - Initial particles before the aperture
        # These can then be incremented as the function runs on the particles
        self.particles_passed = 0
        self.particles_blocked = 0
        self.initial_particles = 0

        # Create two NoneType variables as placeholders for passing positions and directions of particles
        self.passing_positions = None
        self.passing_directions = None

    # Check positions
    def check_particle_position(self, particle):
        """
        Return True if a particle passes through the aperture.
        particle: [x, y, z]
        """
        # Define the cooridinates of the particle
        coordinates = np.asarray(particle, dtype=float)
        # Error handelling for incorrect data shape and infinite values
        if coordinates.shape != (3,):
            raise ValueError("Particle position must have shape (3,).")
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("Particle coordinates must be finite.")
        # Define the shape and then call the function to check for either a circular aperature or rectangular
        if self.shape == "circular":
            return self.circular_aperture(coordinates)
        return self.rectangular_aperture(coordinates)

    # For a circular aperature
    def circular_aperture(self, particle):
        """
        Check circular aperture: x^2 + y^2 <= r^2 
        """
        radius = self.dimensions
        # Define the x and y coordinate using list slicing
        x, y = particle[:2] - self.position[:2]
        # Return a boolean result - True or False on whether it is a circular aperture
        return bool(x**2 + y**2 <= radius**2)

    # For a rectangular aperture
    def rectangular_aperture(self, particle):
        """
        Check rectangular aperture:  
        |x| <= width/2
        |y| <= height/2
        """
        # Get width and height from dimensions input by the user
        width, height = self.dimensions
        # Define the x and y coordinate using list slicing
        x, y = particle[:2] - self.position[:2]
        # Return a boolean result - True or False on whether it is a rectangular aperture
        return bool(abs(x) <= width / 2 and abs(y) <= height / 2)

    # Check an individual proton
    def check_particle(self, particle):
        """
        Check a particle and update statistics.
        """
        # Call check particle position to see if it has made it through the aperture
        # This will make passed = True or False
        passed = self.check_particle_position(particle)
        if passed: # This runs if passed = True
            # Increase particle passed counter by one
            self.particles_passed += 1
        else:
            # Increase blocked counter by one
            self.particles_blocked += 1
        return passed

    # Apply aperture to beam
    def apply(self, beam):
        """
        Apply aperture to the original ProtonBeam class. 
        This returns the passing_positions and passing_directions.
        """
        # Make sure the beam has been created using the ProtonBeam class
        if not isinstance(beam, ProtonBeam):
            raise TypeError("Beam must be a ProtonBeam instance.")
        # Reset statistics - 
        # This sets everything back to the initial numbers so that the class works on a new beam
        self.reset()
        # Generate initial particle arrays
        positions = np.asarray( beam.positions(), dtype=float)
        directions = np.asarray(beam.directions(), dtype=float)
        # Check that arrays generated are allowed
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("Positions must have shape (N, 3).")
        if directions.shape != positions.shape:
            raise ValueError("Directions must have the same shape as positions.")
        if not np.all(np.isfinite(positions)):
            raise ValueError("Positions must contain finite values.")
        if not np.all(np.isfinite(directions)):
            raise ValueError("Directions must contain finite values.")

        # Number of initial particles
        self.initial_particles = len(positions)
        # Create Boolean mask
        # This checks every particles position using check_particle_position(position)
        # Produces a booklean array containing True or False for each particle
        mask = np.array([self.check_particle_position(position) for position in positions], dtype=bool)

        # Filter positions and directions for the ones that have gotten through
        # For example if particle 2 gets through we need to keep its positions and directions
        self.passing_positions = positions[mask].copy()
        self.passing_directions = directions[mask].copy()

        # Calculate how many particles got through 
        self.particles_passed = int(mask.sum())
        # Calsulate how many particles were blocked
        self.particles_blocked = (self.initial_particles - self.particles_passed)

        # Return surviving particle arrays
        return (self.passing_positions, self.passing_directions)

    # Transmission
    def transmission(self):
        """
        Calculate the fraction of particles passing.
        """
        # If no particles are at the start, return 0
        if self.initial_particles == 0:
            return 0.0
        # Calculate the fraction that have gotten through
        return (self.particles_passed / self.initial_particles)

    # Reset the program
    def reset(self):
        """Reset aperture statistics."""
        # Set all counters back to 0
        self.particles_passed = 0
        self.particles_blocked = 0
        self.initial_particles = 0
        # Set postitons and directions back to None
        self.passing_positions = None
        self.passing_directions = None

    # Show the outcomes through printing
    def __repr__(self):
        return (
            f"Aperture(shape={self.shape}, "
            f"dimensions={self.dimensions}, "
            f"position={self.position})"
        )

