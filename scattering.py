import numpy as np

from material import kinematics


def scatter_direction(direction, theta0, rng=None):
    """Apply independent Gaussian transverse deflections to directions."""
    # Create a random number generator
    rng = np.random.default_rng() if rng is None else rng
    # Convert the input directions into a NumPy array
    direction = np.asarray(direction, dtype=float)

    # Check whether a single direction or multiple directions were provided
    single = direction.ndim == 1
    # Convert the directions into a 2D array so they can be processed together
    directions = np.atleast_2d(direction).copy()
    # Calculate the length of each direction vector
    lengths = np.linalg.norm(directions, axis=1, keepdims=True)

    # Check that all directions are valid 3D vectors
    if directions.shape[1] != 3 or np.any(~np.isfinite(directions)):
        raise ValueError("Directions must be finite 3D vectors.")
    # Make sure none of the direction vectors have zero length
    if np.any(lengths == 0):
        raise ValueError("A direction vector of length zero has no direction.")

    # Normalise the vectors so they all have a length of 1
    directions /= lengths

    # Create reference vectors pointing along the z-axis
    reference = np.zeros_like(directions)
    reference[:, 2] = 1.0

    # If a proton is travelling almost parallel to the z-axis,
    # use the x-axis as the reference instead
    parallel = np.abs(directions[:, 2]) > 0.9
    reference[parallel] = [1.0, 0.0, 0.0]

    # Calculate two perpendicular directions to the original proton direction
    first = np.cross(directions, reference)
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = np.cross(directions, first)

    # Make sure there is a scattering angle for each proton
    theta0 = np.broadcast_to(np.asarray(theta0, dtype=float),
                            (len(directions),))
    # Generate random scattering angles in two perpendicular directions
    theta_1 = rng.normal(0.0, 1.0, len(directions)) * theta0
    theta_2 = rng.normal(0.0, 1.0, len(directions)) * theta0

    # Apply the random scattering angles to the original directions
    result = directions + theta_1[:, None] * first + theta_2[:, None] * second
    # Normalise the new directions so they have a length of 1
    result /= np.linalg.norm(result, axis=1, keepdims=True)

    # Return a single direction if only one was provided,
    # otherwise return the full array of directions
    return result[0] if single else result


def highland_scatter(direction, energy, step, props, rng=None):
    """Scatter directions using the Highland approximation.
    """
    # Calculate the highland scattering
    _, _, beta_pc = kinematics(energy)
    theta0 = 13.6 / beta_pc * np.sqrt(np.asarray(step) / props["X0"])
    return scatter_direction(direction, theta0, rng)
