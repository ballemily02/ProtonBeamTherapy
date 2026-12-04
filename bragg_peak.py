import numpy as np
import matplotlib.pyplot as plt

from material import WATER
from scattering import scatter_direction
from material import kinematics


class BraggPeak:
    """Calculate and plot a proton Bragg peak in a water phantom."""

    def __init__(
        self,
        initial_energy=150.0,
        number_of_protons=10000,
        phantom_depth=0.25,
        phantom_width=0.10,
        phantom_height=0.10,
        bin_size=0.001,
        energy_spread=0.0,
        seed=42,
        material=WATER,
    ):
        self.initial_energy = float(initial_energy)
        self.number_of_protons = int(number_of_protons)
        self.phantom_depth = float(phantom_depth)
        self.phantom_width = float(phantom_width)
        self.phantom_height = float(phantom_height)
        self.bin_size = float(bin_size)
        self.energy_spread = float(energy_spread)
        self.seed = seed
        self.material = material
        self._validate_parameters()

    def _validate_parameters(self):
        values = (
            self.initial_energy,
            self.phantom_depth,
            self.phantom_width,
            self.phantom_height,
            self.bin_size,
            self.energy_spread,
        )
        if not np.all(np.isfinite(values)):
            raise ValueError("All BraggPeak parameters must be finite.")
        if self.initial_energy <= 0:
            raise ValueError("initial_energy must be greater than zero.")
        if self.number_of_protons <= 0:
            raise ValueError("number_of_protons must be greater than zero.")
        if np.any(np.asarray(values[1:5]) <= 0):
            raise ValueError("Phantom dimensions and bin_size must be positive.")
        if self.energy_spread < 0:
            raise ValueError("energy_spread cannot be negative.")

    def simulate_bragg_peak(
        self,
        initial_energy=None,
        seed=None,
        positions=None,
        directions=None,
    ):
        """Simulate depth-dependent mean energy deposition per proton."""
        if isinstance(self, (int, float, np.integer, np.floating)):
            initial_energy = float(self)
            seed = 42 if seed is None else seed
            simulation = BraggPeak(initial_energy=initial_energy, seed=seed)
            return simulation.simulate_bragg_peak(initial_energy, seed)

        if initial_energy is None:
            initial_energy = self.initial_energy
        if seed is None:
            seed = self.seed

        rng = np.random.default_rng(seed)
        initial_energy = float(initial_energy)

        if initial_energy <= 0:
            raise ValueError("initial_energy must be greater than zero.")

        if (positions is None) != (directions is None):
            raise ValueError("positions and directions must be provided together.")

        if positions is None:
            count = self.number_of_protons
            positions = np.zeros((count, 3), dtype=float)
            directions = np.zeros((count, 3), dtype=float)
            directions[:, 2] = 1.0
        else:
            positions = np.asarray(positions, dtype=float)
            directions = np.asarray(directions, dtype=float)
            if (
                positions.ndim != 2
                or positions.shape[1] != 3
                or directions.shape != positions.shape
                or len(positions) == 0
            ):
                raise ValueError(
                    "positions and directions must be non-empty arrays "
                    "with matching shape (N, 3)."
                )
            if (
                np.any(~np.isfinite(positions))
                or np.any(~np.isfinite(directions))
            ):
                raise ValueError("Beam positions and directions must be finite.")
            direction_lengths = np.linalg.norm(directions, axis=1)
            if np.any(direction_lengths == 0):
                raise ValueError("Beam directions must have non-zero length.")
            directions = directions / direction_lengths[:, None]
            if np.any(directions[:, 2] <= 0):
                raise ValueError(
                    "All input protons must travel in the positive z direction."
                )

            # Treat the aperture plane as the entrance plane of the water phantom.
            positions = positions.copy()
            positions[:, 2] = 0.0
            count = len(positions)

        energies = np.full(count, initial_energy, dtype=float)
        if self.energy_spread > 0:
            energies = rng.normal(
                initial_energy,
                self.energy_spread,
                count,
            )
            energies = np.maximum(energies, 0.0)

        number_of_bins = int(np.ceil(self.phantom_depth / self.bin_size))
        depth_edges = np.linspace(
            0.0,
            number_of_bins * self.bin_size,
            number_of_bins + 1,
        )
        depth = (depth_edges[:-1] + depth_edges[1:]) / 2.0
        energy_deposited = np.zeros(number_of_bins, dtype=float)

        active = (
            (energies > 0)
            & (positions[:, 0] >= -self.phantom_width / 2.0)
            & (positions[:, 0] < self.phantom_width / 2.0)
            & (positions[:, 1] >= -self.phantom_height / 2.0)
            & (positions[:, 1] < self.phantom_height / 2.0)
        )
        energy_cut = max(1.0, 1.5 * self.material.min_valid_energy())

        while np.any(active):
            indices = np.flatnonzero(active)
            current_positions = positions[indices]
            current_directions = directions[indices]
            current_energies = energies[indices]

            remaining_depth = self.phantom_depth - current_positions[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                boundary_step = remaining_depth / np.maximum(
                    current_directions[:, 2],
                    1e-12,
                )

            step_m = np.minimum(
                self.bin_size,
                np.maximum(boundary_step, 0.0),
            )

            # Do not leave a proton in a zero-length step.
            step_m = np.maximum(step_m, 0.0)
            has_length = step_m > 0
            if not np.any(has_length):
                break

            step_indices = indices[has_length]
            step_m = step_m[has_length]
            step_cm = step_m * 100.0
            step_energies = energies[step_indices]

            evaluation_energies = np.maximum(step_energies, energy_cut)
            stopping = self.material.stopping_power(evaluation_energies)
            deposited = np.minimum(stopping * step_cm, step_energies)

            _, _, beta_pc = kinematics(np.maximum(step_energies, energy_cut))
            theta0 = (
                13.6
                / beta_pc
                * np.sqrt(step_cm / self.material.X0)
            )
            step_directions = scatter_direction(
                directions[step_indices],
                theta0,
                rng=rng,
            )

            midpoint_z = (
                positions[step_indices, 2]
                + step_m * directions[step_indices, 2] / 2.0
            )
            deposited_per_bin, _ = np.histogram(
                midpoint_z,
                bins=depth_edges,
                weights=deposited,
            )
            energy_deposited += deposited_per_bin

            positions[step_indices] += step_directions * step_m[:, None]
            directions[step_indices] = step_directions
            energies[step_indices] -= deposited

            active[:] = False
            active[step_indices] = (
                (energies[step_indices] > 0.0)
                & (positions[step_indices, 2] >= 0.0)
                & (positions[step_indices, 2] < self.phantom_depth)
                & (np.abs(positions[step_indices, 0]) < self.phantom_width / 2.0)
                & (np.abs(positions[step_indices, 1]) < self.phantom_height / 2.0)
                & (directions[step_indices, 2] > 0.0)
            )

        energy_deposited /= count
        peak_depth = depth[int(np.argmax(energy_deposited))]
        self.depth = depth
        self.energy_deposited = energy_deposited
        self.peak_depth = peak_depth

        return depth, energy_deposited, peak_depth

    def plot_bragg_peak(
        self,
        energy=None,
        deposited=None,
        peak=None,
        target_min=0.0,
        target_max=None,
        save_path=None,
    ):
        """Plot an already simulated or newly simulated Bragg curve."""
        if isinstance(self, (int, float, np.integer, np.floating)):
            beam_energy = float(self)
            deposited_data = energy
            peak_depth = deposited
            target_start = peak if peak is not None else 0.0
            target_end = target_min if target_max is None else target_max
            simulation = BraggPeak(initial_energy=beam_energy)
            simulation.depth = np.linspace(
                0.0,
                len(deposited_data) * simulation.bin_size,
                len(deposited_data),
                endpoint=False,
            ) + simulation.bin_size / 2.0
            self = simulation
            energy = beam_energy
            deposited = deposited_data
            peak = peak_depth
            target_min = target_start
            target_max = target_end

        if isinstance(energy, np.ndarray) and deposited is None:
            deposited = energy
            energy = self.initial_energy

        if not hasattr(self, "depth"):
            if deposited is None:
                if energy is None:
                    energy = self.initial_energy
                depth, deposited, peak = self.simulate_bragg_peak(energy)
            else:
                self.depth = (
                    np.arange(len(deposited), dtype=float) * self.bin_size
                    + self.bin_size / 2.0
                )

        if deposited is None:
            deposited = getattr(self, "energy_deposited", None)
        if peak is None:
            peak = getattr(self, "peak_depth", None)
        if target_max is None:
            target_max = getattr(self, "target_max", self.phantom_depth)

        depth = getattr(self, "depth", np.arange(len(deposited)) * self.bin_size)
        energy = self.initial_energy if energy is None else energy

        figure = plt.figure(figsize=(10, 6))
        plt.plot(
            depth * 100,
            deposited,
            color="darkviolet",
            label=f"{energy:g} MeV",
        )
        plt.axvspan(
            target_min * 100,
            target_max * 100,
            color="lightgreen",
            alpha=0.3,
            label="Target",
        )
        plt.axvline(
            (target_min + target_max) * 50,
            color="green",
            linestyle="--",
            label="Target centre",
        )
        plt.axvline(
            peak * 100,
            color="red",
            linestyle="--",
            label="Bragg peak",
        )
        plt.xlabel("Depth in water / cm")
        plt.ylabel("Mean energy deposited per proton / MeV per bin")
        plt.title(f"Bragg peak for {energy:g} MeV protons")
        plt.xlim(0, max(target_max * 100 + 4, depth[-1] * 100))
        plt.grid(alpha=0.3)
        plt.legend()
        if save_path is not None:
            figure.savefig(save_path, format="pdf", bbox_inches="tight")
        plt.show()

        print(f"Bragg peak depth: {peak * 100:.2f} cm")
        print(f"Peak deposition: {np.max(deposited):.3f} MeV/bin/proton")
        print("Inside target:", target_min <= peak <= target_max)


_default_bragg_peak = BraggPeak()


def simulate_bragg_peak(
    initial_energy,
    seed=42,
    positions=None,
    directions=None,
    phantom_depth=0.25,
    phantom_width=0.10,
    phantom_height=0.10,
    bin_size=0.001,
):
    """Module-level helper used by the proton therapy notebook."""
    proton_count = (
        len(positions) if positions is not None else _default_bragg_peak.number_of_protons
    )
    simulation = BraggPeak(
        initial_energy=initial_energy,
        number_of_protons=proton_count,
        phantom_depth=phantom_depth,
        phantom_width=phantom_width,
        phantom_height=phantom_height,
        bin_size=bin_size,
        seed=seed,
    )
    return simulation.simulate_bragg_peak(
        initial_energy,
        seed,
        positions=positions,
        directions=directions,
    )


def plot_bragg_peak(
    energy,
    deposited,
    peak,
    target_min,
    target_max,
    depth=None,
):
    """Module-level plot helper used by the proton therapy notebook."""
    if depth is not None:
        _default_bragg_peak.depth = np.asarray(depth, dtype=float)
    return _default_bragg_peak.plot_bragg_peak(
        energy=energy,
        deposited=deposited,
        peak=peak,
        target_min=target_min,
        target_max=target_max,
    )
