import numpy as np

from geometry import Geometry, _normalise
from material import K_BB, PhysicsError, bethe_log_term, kinematics


STOPPED, ESCAPED = 0, 1


def _beam_arrays(beam):
    if isinstance(beam, (tuple, list)) and len(beam) == 3:
        positions, directions, energies = beam
    elif hasattr(beam, "generate"):
        positions, directions, energies = beam.generate()
    else:
        try:
            positions = beam.positions()
            directions = beam.directions()
            energies = beam.energies()
        except AttributeError as error:
            raise TypeError(
                "beam must provide generate(), or positions(), directions(), "
                "and energies() methods."
            ) from error

    positions = np.asarray(positions, dtype=float)
    directions = _normalise(directions)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise PhysicsError("positions must have shape (N, 3).")
    if len(positions) != len(directions):
        raise PhysicsError("positions and directions differ in length.")
    energies = np.asarray(energies, dtype=float)
    if energies.ndim == 0:
        energies = np.full(len(positions), float(energies))
    energies = np.broadcast_to(energies, (len(positions),)).copy()
    return positions, directions, energies


def propagate(beam, geometry, max_step=0.02, frac_loss=0.01,
              energy_cut=1.0, scatter=None, straggle=None,
              record_steps=False, max_iter=200000):
    """Move every proton through ``geometry`` until it stops or escapes."""
    if not isinstance(geometry, Geometry):
        raise TypeError("geometry must be a Geometry instance.")
    positions, directions, energies = _beam_arrays(beam)
    if not len(positions):
        raise PhysicsError("The beam contains no protons.")
    if not np.all(np.isfinite(positions)):
        raise PhysicsError("Positions must be finite.")
    if np.any(~np.isfinite(energies)) or np.any(energies <= 0):
        raise PhysicsError("Every proton needs a kinetic energy > 0.")
    if not geometry.components:
        raise PhysicsError("The geometry is empty - nothing to propagate through.")
    max_step = float(max_step)
    frac_loss = float(frac_loss)
    energy_cut = float(energy_cut)
    if not np.isfinite(max_step) or max_step <= 0:
        raise PhysicsError("max_step must be finite and > 0.")
    if not np.isfinite(frac_loss) or frac_loss <= 0:
        raise PhysicsError("frac_loss must be finite and > 0.")
    if not np.isfinite(energy_cut) or energy_cut <= 0:
        raise PhysicsError("energy_cut must be finite and > 0.")

    components = geometry.components
    Z_over_A = np.array([component.material.Z_over_A for component in components])
    excitation = np.array([component.material.I for component in components])
    density = np.array([component.material.density for component in components])
    radiation_length = np.array([component.material.X0 for component in components])

    count = len(energies)
    component_count = len(components)
    start = positions.copy()
    alive = np.ones(count, dtype=bool)
    status = np.full(count, STOPPED)
    stop_component = np.full(count, -1)
    path = np.zeros((count, component_count))
    lost = np.zeros((count, component_count))
    recorded = {"position": [], "energy_lost": [], "component": [], "proton": []}
    epsilon = 1e-6
    iterations = 0

    while alive.any():
        iterations += 1
        if iterations > max_iter:
            raise RuntimeError("Too many steps - check the geometry.")
        active = np.nonzero(alive)[0]
        current_positions = positions[active]
        current_directions = directions[active]
        current_energy = energies[active]
        component_ids = geometry.locate(current_positions)
        boundary = geometry.distance_to_boundary(
            current_positions, current_directions
        )

        vacuum = component_ids < 0
        if vacuum.any():
            vacuum_indices = active[vacuum]
            gone = ~np.isfinite(boundary[vacuum])
            status[vacuum_indices[gone]] = ESCAPED
            alive[vacuum_indices[gone]] = False
            entering = vacuum_indices[~gone]
            positions[entering] += (
                directions[entering] * (boundary[vacuum][~gone] + epsilon)[:, None]
            )

        inside = ~vacuum
        if not inside.any():
            continue
        indices = active[inside]
        component_ids = component_ids[inside]
        current_positions = current_positions[inside]
        current_directions = current_directions[inside]
        current_energy = current_energy[inside]
        boundary = boundary[inside]

        log_term = bethe_log_term(current_energy, excitation[component_ids])
        _, beta_squared, _ = kinematics(current_energy)
        stopping = (
            K_BB * Z_over_A[component_ids] / beta_squared
            * np.maximum(log_term, 1e-12) * density[component_ids]
        )
        step = np.minimum.reduce([
            np.full(len(current_energy), max_step),
            frac_loss * current_energy / stopping,
            boundary + epsilon,
        ])
        midpoint_energy = np.maximum(
            current_energy - 0.5 * stopping * step, 0.5 * energy_cut
        )
        midpoint_log = bethe_log_term(
            midpoint_energy, excitation[component_ids]
        )
        _, midpoint_beta_squared, _ = kinematics(midpoint_energy)
        midpoint_stopping = np.where(
            midpoint_log > 0,
            K_BB * Z_over_A[component_ids] / midpoint_beta_squared
            * midpoint_log * density[component_ids],
            stopping,
        )
        energy_loss = midpoint_stopping * step

        props = None
        if scatter is not None or straggle is not None:
            props = {
                "Z_over_A": Z_over_A[component_ids],
                "I": excitation[component_ids],
                "density": density[component_ids],
                "X0": radiation_length[component_ids],
                "component": component_ids,
            }
        if straggle is not None:
            energy_loss = straggle(
                energy_loss, midpoint_energy, step, props
            )
        energy_loss = np.clip(energy_loss, 0.0, current_energy)
        new_positions = current_positions + current_directions * step[:, None]
        new_directions = current_directions
        if scatter is not None:
            new_directions = _normalise(
                scatter(current_directions, midpoint_energy, step, props)
            )
        new_energy = current_energy - energy_loss

        np.add.at(path, (indices, component_ids), step)
        np.add.at(lost, (indices, component_ids), energy_loss)
        if record_steps:
            recorded["position"].append(
                0.5 * (current_positions + new_positions)
            )
            recorded["energy_lost"].append(energy_loss)
            recorded["component"].append(component_ids)
            recorded["proton"].append(indices)

        positions[indices] = new_positions
        directions[indices] = new_directions
        energies[indices] = new_energy

        stopped = new_energy < energy_cut
        if stopped.any():
            stopped_indices = indices[stopped]
            stopped_components = component_ids[stopped]
            np.add.at(lost, (stopped_indices, stopped_components),
                      new_energy[stopped])
            if record_steps:
                recorded["position"].append(new_positions[stopped])
                recorded["energy_lost"].append(new_energy[stopped])
                recorded["component"].append(stopped_components)
                recorded["proton"].append(stopped_indices)
            energies[stopped_indices] = 0.0
            stop_component[stopped_indices] = stopped_components
            alive[stopped_indices] = False

    result = {
        "components": [component.name for component in components],
        "start_position": start,
        "final_position": positions,
        "final_direction": directions,
        "final_energy": energies,
        "status": status,
        "stop_component": stop_component,
        "path_length": path,
        "energy_lost": lost,
        "n_iterations": iterations,
    }
    if record_steps:
        result["steps"] = {
            key: np.concatenate(values) if values else np.array([])
            for key, values in recorded.items()
        }
    return result


def summarise(result):
    """Print a short summary of a ``propagate`` result."""
    status = result["status"]
    print(f"{len(status)} protons: {np.sum(status == STOPPED)} stopped, "
          f"{np.sum(status == ESCAPED)} left the geometry")
    print(f"{'component':<16}{'mean path [cm]':>15}"
          f"{'mean E lost [MeV]':>19}{'stopped here':>14}")
    for index, name in enumerate(result["components"]):
        print(f"{name:<16}{result['path_length'][:, index].mean():>15.3f}"
              f"{result['energy_lost'][:, index].mean():>19.3f}"
              f"{np.sum(result['stop_component'] == index):>14d}")
