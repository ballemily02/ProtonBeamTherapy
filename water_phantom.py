
import numpy as np
from material import Material, PhysicsError, WATER


class WaterPhantom:
    """Simulate energy deposition from protons in a rectangular water phantom.

    Distances are in metres and energies are in MeV.

    Coordinate system:
        x = phantom width
        y = phantom height
        z = phantom depth (proton beam direction)

    The phantom is centred at `center`. Protons enter through the
    front face and travel in the positive z direction.
    """

    # Initialise the water phantom
    def __init__(
        self,
        width,
        depth,
        height,
        bin_size,
        center=(0.0, 0.0, 0.0),
        material=WATER,
    ):

        # Define phantom dimensions
        self.width = self._positive("width", width)
        self.depth = self._positive("depth", depth)
        self.height = self._positive("height", height)

        # Define voxel size
        self.bin_size = self._positive("bin_size", bin_size)

        # Define phantom position
        self.center = self._vector(center, "center")

        # Define phantom material
        if not isinstance(material, Material):
            raise TypeError("material must be a Material instance.")

        if not material.has_density:
            raise PhysicsError("material must have a density.")

        self.material = material

        # Define phantom dimensions in x, y, z order
        self.shape = np.array([
            self.width,
            self.height,
            self.depth
        ])

        # Create the 3D voxel 
        # Calculate the number of voxels in each direction
        self.number_x, self.number_y, self.number_z = (
            np.ceil(self.shape / self.bin_size).astype(int)
        )

        # Create an empty 3D array for energy deposition
        self.energy_deposited = np.zeros(
            (self.number_x, self.number_y, self.number_z),
            dtype=float
        )

        # Store the result of the most recent simulation
        self.last_result = None

    # Validate 
    @staticmethod
    def _positive(name, value):

        value = float(value)

        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"{name} must be finite and greater than zero."
            )

        return value

    @staticmethod
    def _vector(value, name):

        vector = np.asarray(value, dtype=float)

        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(
                f"{name} must contain three finite values."
            )

        return vector.copy()

    # Define phantom boundaries
    @property
    def bounds(self):

        half_shape = self.shape / 2.0

        lower = self.center - half_shape
        upper = self.center + half_shape

        return lower, upper

    @property
    def entrance_z(self):

        lower, upper = self.bounds

        return lower[2]

    @property
    def energy_deposited_per_bins(self):
        """Compatibility with the original notebook variable."""

        return self.energy_deposited

    @property
    def total_deposited_energy(self):
        """Total energy deposited in the phantom in MeV."""

        return float(self.energy_deposited.sum())

    # Generate the protons
    def generate_protons(
        self,
        initial_kinetic_energy,
        number_of_protons=1,
        positions=None,
        directions=None,
    ):
        """Generate protons with specified energies, positions and directions.

        Returns arrays containing the initial energy, position and
        direction of every proton.
        """

        # Define the initial kinetic energy of the protons
        energies = np.asarray(initial_kinetic_energy, dtype=float)

        if energies.ndim == 0:

            count = int(number_of_protons)

            if count <= 0:
                raise ValueError(
                    "number_of_protons must be greater than zero."
                )

            energies = np.full(count, float(energies))

        elif energies.ndim == 1:

            count = len(energies)

            if count == 0:
                raise ValueError(
                    "initial_kinetic_energy must not be empty."
                )

        else:
            raise ValueError(
                "initial_kinetic_energy must be a scalar or 1-D array."
            )

        if np.any(~np.isfinite(energies)) or np.any(energies <= 0):
            raise ValueError(
                "Every proton must have a finite positive energy."
            )

        # Define the starting positions of the protons
        if positions is None:

            positions = np.tile(
                [
                    self.center[0],
                    self.center[1],
                    self.entrance_z
                ],
                (count, 1)
            )

        else:

            positions = np.asarray(positions, dtype=float)

            if positions.shape != (count, 3):
                raise ValueError(
                    "positions must have shape (N, 3)."
                )

        # Define the direction of travel of the protons
        if directions is None:

            directions = np.tile(
                [0.0, 0.0, 1.0],
                (count, 1)
            )

        else:

            directions = np.asarray(directions, dtype=float)

            if directions.shape != (count, 3):
                raise ValueError(
                    "directions must have shape (N, 3)."
                )

            lengths = np.linalg.norm(directions, axis=1)

            if np.any(~np.isfinite(directions)) or np.any(lengths == 0):
                raise ValueError(
                    "directions must be finite, non-zero vectors."
                )

            # Normalise the direction vectors
            directions = directions / lengths[:, None]

        if np.any(~np.isfinite(positions)):
            raise ValueError(
                "positions must contain finite values."
            )

        # This model assumes a straight beam travelling along +z
        if (
            np.any(directions[:, 2] <= 0)
            or np.any(np.abs(directions[:, :2]) > 1e-12)
        ):
            raise ValueError(
                "Protons must travel in the positive z direction."
            )

        return energies.copy(), positions.copy(), directions.copy()

    # Simulate the proton energy loss in the phantom
    def simulate(
        self,
        initial_kinetic_energy,
        number_of_protons=1,
        positions=None,
        directions=None,
        step_size=None,
        energy_cut=1.0,
        reset=True,
    ):
        """Track protons through the phantom and calculate energy deposition."""

        # Clear previous energy deposition if requested
        if reset:
            self.reset()

        # Define the simulation step size
        if step_size is None:
            step_size = self.bin_size
        else:
            step_size = self._positive("step_size", step_size)

        energy_cut = self._positive("energy_cut", energy_cut)

        # Generate the protons
        energies, positions, directions = self.generate_protons(
            initial_kinetic_energy,
            number_of_protons,
            positions,
            directions,
        )

        count = len(energies)

        # Define the phantom boundaries
        lower, upper = self.bounds

        # Track which protons are still travelling
        active = np.ones(count, dtype=bool)

        # Track which protons stop inside the phantom
        stopped = np.zeros(count, dtype=bool)

        # Protons already below the energy cut have stopped
        stopped[energies <= energy_cut] = True
        active[energies <= energy_cut] = False

        # Find the minimum valid energy for stopping-power calculations
        minimum_energy = max(
            energy_cut,
            1.5 * self.material.min_valid_energy()
        )

        # Track protons through the phantom
        while np.any(active):

            # Check which protons are still inside the phantom
            inside = np.all(
                (positions >= lower) & (positions < upper),
                axis=1
            )

            # Remove protons that have escaped
            active &= inside

            if not np.any(active):
                break

            # Find the indices of the protons still travelling
            indices = np.flatnonzero(active)

            # Get their current energies
            current_energy = energies[indices]

            # Calculate the remaining distance to the back face
            remaining_distance = upper[2] - positions[indices, 2]

            # Prevent protons from travelling beyond the phantom
            step = np.minimum(step_size, remaining_distance)

            # Calculate energy loss
            # Use a valid energy when evaluating stopping power
            evaluation_energy = np.maximum(
                current_energy,
                minimum_energy
            )

            # Calculate stopping power in MeV/cm
            stopping = self.material.stopping_power(
                evaluation_energy
            )

            # Convert the step length from metres to centimetres
            step_cm = step * 100.0

            # Calculate the energy deposited by each proton
            deposited = np.minimum(
                stopping * step_cm,
                current_energy
            )

            # Assign energy to the correct voxel
            # Calculate the midpoint of each proton's step
            midpoint_position = positions[indices].copy()

            midpoint_position[:, 2] += step / 2.0

            # Calculate position relative to the lower phantom boundary
            relative_position = midpoint_position - lower

            # Convert the physical positions into voxel indices
            voxel = np.floor(
                relative_position / self.bin_size
            ).astype(int)

            # Check that the voxel indices are valid
            valid = np.all(
                (voxel >= 0)
                & (voxel < np.array([
                    self.number_x,
                    self.number_y,
                    self.number_z
                ])),
                axis=1
            )

            # Add the deposited energy to the corresponding voxels
            np.add.at(
                self.energy_deposited,
                (
                    voxel[valid, 0],
                    voxel[valid, 1],
                    voxel[valid, 2]
                ),
                deposited[valid]
            )

            # Update the photon energy and position
            # Reduce the proton kinetic energy
            energies[indices] -= deposited

            # Move the protons along the positive z direction
            positions[indices, 2] += step

            # Check whether any protons have stopped
            finished = energies[indices] <= energy_cut

            stopped[indices[finished]] = True

            active[indices[finished]] = False

        # Store the simulation results
        self.last_result = {
            "initial_energy": np.asarray(
                initial_kinetic_energy
            ).copy(),

            "final_energy": energies.copy(),

            "final_position": positions.copy(),

            "stopped": stopped.copy(),

            "escaped": ~stopped
        }

        # Return the 3D energy deposition array
        return self.energy_deposited.copy()

    # Reset the phantom
    def reset(self):
        """Clear all previously deposited energy."""
        self.energy_deposited.fill(0.0)
        self.last_result = None

    # DELETE
    def deposit_energy(self, *args, **kwargs):
        """Alternative name for the simulation method."""
        return self.simulate(*args, **kwargs)
