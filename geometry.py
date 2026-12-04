# Import the required libraries and classes
import numpy as np
from material import PhysicsError, _positive

def _vec3(value, name="vector"):
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != 3 or not np.all(np.isfinite(array)):
        raise PhysicsError(f"{name} must be 3 finite numbers, got {value!r}.")
    return array

def _normalise(directions):
    array = np.atleast_2d(np.asarray(directions, dtype=float))
    if array.shape[1] != 3 or not np.all(np.isfinite(array)):
        raise PhysicsError("Directions must be finite 3D vectors.")
    lengths = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise PhysicsError("A direction vector of length zero has no direction.")
    return array / lengths

class Shape:
    """Base class for shapes intersected by straight particle paths."""
    # Define shared methods for all shape types
    name = "shape"
    def __init__(self, center=(0, 0, 0)):
        self.center = _vec3(center, "center")

    def volume(self):
        raise NotImplementedError

    def contains(self, points):
        raise NotImplementedError

    def intersect(self, origins, directions):
        raise NotImplementedError

    def path_length(self, origin, direction=(0, 0, 1)):
        """Return the physical thickness crossed by a ray from ``origin``."""
        # Calculate the distance travelled through the shape
        origins = _vec3(origin, "origin")[None, :]
        directions = _normalise(direction)
        t_in, t_out = (float(values[0]) for values in
                       self.intersect(origins, directions))
        if np.isnan(t_in) or t_out <= 0:
            raise PhysicsError(
                f"The ray from {origins[0].tolist()} along "
                f"{directions[0].round(3).tolist()} does not pass through "
                f"this {self.name}, so no depth exists."
            )
        return t_out - max(t_in, 0.0)

    @staticmethod
    def _quadratic(A, B, C):
        """Return roots of ``A*t**2 + 2*B*t + C = 0``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            discriminant = B * B - A * C
            square_root = np.sqrt(np.where(discriminant >= 0,
                                           discriminant, np.nan))
            return (-B - square_root) / A, (-B + square_root) / A

    @staticmethod
    def _slab(origins, directions, half):
        parallel = np.abs(directions) < 1e-15
        safe_directions = np.where(parallel, 1.0, directions)
        t1 = (-half - origins) / safe_directions
        t2 = (half - origins) / safe_directions
        inside = np.abs(origins) <= half
        lower = np.where(parallel, np.where(inside, -np.inf, np.inf),
                         np.minimum(t1, t2))
        upper = np.where(parallel, np.where(inside, np.inf, -np.inf),
                         np.maximum(t1, t2))
        return lower, upper

    @staticmethod
    def _finish(t_in, t_out):
        miss = ~(t_in <= t_out)
        return np.where(miss, np.nan, t_in), np.where(miss, np.nan, t_out)


class Sphere(Shape):
    name = "sphere"

    def __init__(self, radius, center=(0, 0, 0)):
        super().__init__(center)
        self.radius = _positive("sphere radius", radius)

    def volume(self):
        return 4.0 / 3.0 * np.pi * self.radius**3

    def contains(self, points):
        relative = np.atleast_2d(points) - self.center
        return np.sum(relative * relative, axis=1) <= self.radius**2

    def intersect(self, origins, directions):
        relative = np.atleast_2d(origins) - self.center
        directions = _normalise(directions)
        B = np.sum(relative * directions, axis=1)
        C = np.sum(relative * relative, axis=1) - self.radius**2
        return self._finish(*self._quadratic(np.ones_like(B), B, C))


class Cuboid(Shape):
    """Axis-aligned box with side lengths ``lx``, ``ly`` and ``lz``."""
    # Represent an axis aligned box
    name = "cuboid"

    def __init__(self, lx, ly, lz, center=(0, 0, 0)):
        super().__init__(center)
        self.size = np.array([
            _positive("cuboid length lx", lx),
            _positive("cuboid length ly", ly),
            _positive("cuboid length lz", lz),
        ])

    def volume(self):
        return float(np.prod(self.size))

    def contains(self, points):
        relative = np.abs(np.atleast_2d(points) - self.center)
        return np.all(relative <= self.size / 2, axis=1)

    def intersect(self, origins, directions):
        origins = np.atleast_2d(origins) - self.center
        directions = _normalise(directions)
        t_in = np.full(len(origins), -np.inf)
        t_out = np.full(len(origins), np.inf)
        for axis in range(3):
            lower, upper = self._slab(
                origins[:, axis], directions[:, axis], self.size[axis] / 2
            )
            t_in = np.maximum(t_in, lower)
            t_out = np.minimum(t_out, upper)
        return self._finish(t_in, t_out)


class Cylinder(Shape):
    """Circular cylinder whose axis points along x, y or z."""
    # Represent a cylinder along an axis
    name = "cylinder"

    def __init__(self, radius, length, axis="z", center=(0, 0, 0)):
        super().__init__(center)
        if axis not in ("x", "y", "z"):
            raise PhysicsError("Cylinder axis must be 'x', 'y' or 'z'.")
        self.radius = _positive("cylinder radius", radius)
        self.length = _positive("cylinder length", length)
        self.axis = axis
        self._axis_index = "xyz".index(axis)
        self._transverse = [
            index for index in range(3) if index != self._axis_index
        ]

    def volume(self):
        return np.pi * self.radius**2 * self.length

    def contains(self, points):
        relative = np.atleast_2d(points) - self.center
        i, j = self._transverse
        radius_squared = relative[:, i]**2 + relative[:, j]**2
        return ((radius_squared <= self.radius**2) &
                (np.abs(relative[:, self._axis_index]) <= self.length / 2))

    def intersect(self, origins, directions):
        origins = np.atleast_2d(origins) - self.center
        directions = _normalise(directions)
        i, j = self._transverse
        A = directions[:, i]**2 + directions[:, j]**2
        B = origins[:, i] * directions[:, i] + origins[:, j] * directions[:, j]
        C = origins[:, i]**2 + origins[:, j]**2 - self.radius**2
        parallel = A < 1e-15
        t1, t2 = self._quadratic(np.where(parallel, 1.0, A), B, C)
        t1 = np.where(parallel, np.where(C <= 0, -np.inf, np.nan), t1)
        t2 = np.where(parallel, np.where(C <= 0, np.inf, np.nan), t2)
        lower, upper = self._slab(
            origins[:, self._axis_index],
            directions[:, self._axis_index],
            self.length / 2,
        )
        return self._finish(np.maximum(t1, lower), np.minimum(t2, upper))


class Component:
    """A shape filled with a material."""
    # Connect a shape to a material

    def __init__(self, name, shape, material):
        if not isinstance(shape, Shape):
            raise PhysicsError(f"{name}: shape must be a Shape object.")
        if not material.has_density:
            raise PhysicsError(
                f"{name}: material '{material.name}' has no density, so "
                "protons cannot be tracked in it."
            )
        self.name = str(name)
        self.shape = shape
        self.material = material

    def mass(self):
        return self.material.density * self.shape.volume()


class Geometry:
    """Ordered components; later components win in overlapping regions."""
    # Store and manage all components

    def __init__(self, components=()):
        self.components = list(components)

    def add(self, component):
        if not isinstance(component, Component):
            raise PhysicsError("Only Component objects can be added.")
        self.components.append(component)
        return component

    def locate(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        indices = np.full(len(points), -1, dtype=int)
        for index, component in enumerate(self.components):
            indices[component.shape.contains(points)] = index
        return indices

    def distance_to_boundary(self, points, directions, tiny=1e-9):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        directions = _normalise(directions)
        best = np.full(len(points), np.inf)
        for component in self.components:
            for distances in component.shape.intersect(points, directions):
                valid = np.isfinite(distances) & (distances > tiny)
                best = np.where(valid & (distances < best), distances, best)
        return best

