# Import required libraries
import re
import numpy as np

# Define a custom physics error
class PhysicsError(ValueError):
    """Raised when a material or physics value is not physically valid."""

# Store constants used in the calculations
M_P = 938.27208943        # proton rest energy (MeV)
M_E = 0.51099895          # electron rest energy (MeV)
K_BB = 0.307075           # 4 pi N_A r_e^2 m_e c^2 (MeV cm^2 / mol) - for use in the Bethe–Bloch equation
N_A = 6.02214076e23       # Avogadro's number (1/mol)
E_MAX_MODEL = 1000.0      # no density-effect correction above this energy

# Store element properties used by the material class
# key (element symbol) : value (Z, A (g/mol), I (eV))
ELEMENTS = {
    "H": (1, 1.008, 19.2), # Hydrogen
    "Be": (4, 9.0122, 63.7), # Beryllium
    "C": (6, 12.011, 78.0), # Carbon
    "N": (7, 14.007, 82.0), # Nitrogen
    "O": (8, 15.999, 95.0), # Oxygen
    "Na": (11, 22.990, 149.0), # Sodium
    "Mg": (12, 24.305, 156.0), # Magnesium
    "Al": (13, 26.982, 166.0), # Aluminium
    "Si": (14, 28.085, 173.0), # Sillicon
    "P": (15, 30.974, 173.0), # Phosphorus
    "S": (16, 32.06, 180.0), # Sulfur
    "Cl": (17, 35.45, 174.0), # Chlorine
    "Ar": (18, 39.948, 188.0), # Argon
    "K": (19, 39.098, 190.0), # Potassium
    "Ca": (20, 40.078, 191.0), # Calcium
    "Ti": (22, 47.867, 233.0), # Titanium
    "Fe": (26, 55.845, 286.0), # Iron
    "Cu": (29, 63.546, 322.0), # Copper
    "Zn": (30, 65.38, 330.0), # Zinc
    "Ta": (73, 180.95, 718.0), # Tantalum
    "W": (74, 183.84, 727.0), # Tungsten
    "Pb": (82, 207.2, 823.0), # Lead
}


def _positive(name, value):
    """Convert a value to float and require it to be positive."""
    # Check that a numeric value is positive
    value = float(value)
    if value <= 0:
        raise PhysicsError(f"{name} must be positive.")
    return value


def _trapz(y, x):
    """Calculate the integral using the trapezoidal rule."""
    # Integrate values using the trapezoidal rule
    return np.trapezoid(y, x)


def kinematics(T):
    """Calculate relativistic quantities for a given kinetic energy."""
    # Calculate basic relativistic quantities
    gamma = 1 + T / M_P
    beta2 = 1 - 1 / gamma**2

    return gamma, beta2, beta2 * (T + M_P)


def bethe_log_term(T, I_eV):
    """Calculate the logarithmic term in the Bethe-Bloch equation."""
    # Calculate the logarithmic part of Bethe-Bloch
    gamma, beta2, _ = kinematics(T)
    bg2 = beta2 * gamma**2
    mass_ratio = M_E / M_P
    t_max = (2 * M_E * bg2) / (1 + 2 * gamma * mass_ratio + mass_ratio**2)
    I = np.asarray(I_eV) * 1e-6
    return 0.5 * np.log(2 * M_E * bg2 * t_max / I**2) - beta2


def parse_formula(formula):
    """Convert a chemical formula into element counts."""
    # Split a chemical formula into element counts
    if not isinstance(formula, str):
        raise PhysicsError("Formula must be a string.")

    tokens = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", formula)
    counts = {}
    for symbol, number in tokens:
        if number == "":
            number = 1.0
        else:
            number = float(number)
        counts[symbol] = counts.get(symbol, 0) + number
    return counts


def radiation_length_element(Z, A):
    """Return an element's radiation length in g/cm^2."""
    # Estimate radiation length for one element
    return 716.4 * A / (Z * (Z + 1) * np.log(287.0 / np.sqrt(Z)))


class Material:
    """Describes a material (homogenous), including its chemical composition and density.

        composition : Chemical formula (e.g. "H2O") or a dictionary of elements and amounts.
        density     : Density in g/cm^3. Can be left empty if mass and volume are provided.
        I           : Mean excitation energy in eV. Calculated from the composition if not given.
        by          : Whether the composition is given as mass fractions or atom counts.
        """
    # Represent one material and its physical properties

    # Initialise the material with its name, composition and physical properties
    def __init__(self, name, composition, density=None, I=None, by="mass"):
        # Store the material name as a string
        self.name = str(name)
        # If the composition is given as a chemical formula, convert it into a dictionary of element symbols and atom counts
        if isinstance(composition, str):
            composition, by = parse_formula(composition), "atoms"
        # Check that a valid composition has been provided
        if not isinstance(composition, dict) or not composition:
            raise PhysicsError(f"{name}: composition must be a formula or non-empty dict.")
        # Check how the composition amounts are being specified
        if by not in ("mass", "atoms"):
            raise PhysicsError("by must be 'mass' or 'atoms'.")
        # Check that each element exists in our database and has a positive amount
        for sym, amt in composition.items():
            if sym not in ELEMENTS:
                raise PhysicsError(f"{name}: no data for element '{sym}'.")
            _positive(f"{name}: amount of {sym}", amt)
        # Create arrays containing the properties of each element in the material
        syms = list(composition)

        # Atomic number, atomic mass and mean excitation energy
        Z = np.array([ELEMENTS[s][0] for s in syms], float)
        A = np.array([ELEMENTS[s][1] for s in syms], float)
        Ie = np.array([ELEMENTS[s][2] for s in syms], float)

        # Store the amount of each element in the composition
        amt = np.array([composition[s] for s in syms], float)

        if by == "atoms":                       # w_i = n_i A_i / sum n_j A_j
            w = amt * A / np.sum(amt * A)
        else:
            w = amt / amt.sum()
        self.elements = syms
        self.mass_fractions = dict(zip(syms, w))

        # Z/A = sum w_i Z_i / A_i, effective Z, A = atom-weighted means
        self.Z_over_A = float(np.sum(w * Z / A))
        n = w / A
        self.A_eff = float(np.sum(n * A) / np.sum(n))
        self.Z_eff = float(np.sum(n * Z) / np.sum(n))
        # Bragg additivity:  ln I = sum w_i (Z_i/A_i) ln I_i / (Z/A)
        if I is None:
            I = np.exp(np.sum(w * Z / A * np.log(Ie)) / self.Z_over_A)
        self.I = _positive(f"{name}: mean excitation energy I", I)

        # 1/X0 = sum w_i / X0_i   (g/cm^2)
        self.X0_mass = float(1.0 / np.sum(w / radiation_length_element(Z, A)))

        self._density = None
        if density is not None:
            self.density = density

    # Store and check the material density
    @property
    def density(self):
        if self._density is None:
            raise PhysicsError(f"{self.name}: density is unknown.")
        return self._density

    @density.setter
    def density(self, rho):
        self._density = _positive(f"{self.name}: density", rho)

    @property
    def has_density(self):
        return self._density is not None

    @property
    def X0(self):
        """Radiation length [cm] (needs density)."""
        # Return radiation length in centimetres
        return self.X0_mass / self.density

    def _check_energy(self, T):
        T = np.asarray(T, dtype=float)
        if np.any(~np.isfinite(T)) or np.any(T <= 0):
            raise PhysicsError("Proton kinetic energy must be > 0 MeV.")
        if np.any(T > E_MAX_MODEL):
            raise PhysicsError(f"E > {E_MAX_MODEL} MeV is outside this model "
                               "(no density-effect correction).")
        return T

    def mass_stopping_power(self, T):
        """Bethe-Bloch  S/rho  [MeV cm^2/g]"""
        # Calculate stopping power per unit density
        T = self._check_energy(T)
        L = bethe_log_term(T, self.I)
        if np.any(L <= 0):
            bad = float(np.min(np.atleast_1d(T)[np.atleast_1d(L) <= 0]))
            raise PhysicsError(
                f"{self.name}: Bethe-Bloch is not valid at {bad:.3g} MeV (below "
                f"~{self.min_valid_energy():.2g} MeV it gives a negative "
                "stopping power). No value can be given here.")
        _, beta2, _ = kinematics(T)
        return K_BB * self.Z_over_A / beta2 * L

    def stopping_power(self, T):
        """Linear stopping power  dE/dx  [MeV/cm]  (needs density)"""
        # Calculate stopping power per unit thickness
        return self.mass_stopping_power(T) * self.density

    def min_valid_energy(self):
        """Lowest energy [MeV] at which Bethe-Bloch gives S > 0."""
        # Find the lower energy limit for the model
        lo, hi = 1e-4, 50.0
        for _ in range(60):
            mid = np.sqrt(lo * hi)
            lo, hi = (lo, mid) if bethe_log_term(mid, self.I) > 0 else (mid, hi)
        return hi

    def csda_range(self, T, T_low=None, n=4000):
        """R = integral dE / S(E)  [cm]  (needs density)"""
        # Integrate stopping power to estimate proton range
        T = float(self._check_energy(T))
        T_low = T_low or max(1.0, 1.5 * self.min_valid_energy())
        if T <= T_low:
            raise PhysicsError(f"{self.name}: range below {T_low:.2g} MeV "
                               "cannot be calculated with Bethe-Bloch.")
        E = np.geomspace(T_low, T, n)
        return float(_trapz(1.0 / self.stopping_power(E), E))

    def areal_density(self, thickness):
        """rho * t  [g/cm^2]"""
        # Convert thickness to areal density
        return self.density * _positive("thickness", thickness)

    def water_equivalent_thickness(self, thickness, T=150.0):
        """t * S_material(T) / S_water(T)  [cm]"""
        # Convert material thickness to water equivalent thickness
        thickness = _positive("thickness", thickness)
        return thickness * self.stopping_power(T) / WATER.stopping_power(T)

    def summary(self):
        rho = f"{self._density:.4g}" if self.has_density else "unknown"
        x0 = f"{self.X0:.4g}" if self.has_density else "needs density"
        return (f"{self.name:<15} rho={rho:>8} g/cm3  Z/A={self.Z_over_A:.4f}  "
                f"Z_eff={self.Z_eff:5.2f}  A_eff={self.A_eff:6.2f}  "
                f"I={self.I:6.1f} eV  X0={self.X0_mass:6.2f} g/cm2 = {x0} cm")

    def __repr__(self):
        return f"Material({self.name!r})"

# Water and materials
WATER = Material("Water", "H2O", density=1.0, I=75.0)
MATERIALS = {
    "water": WATER,
    "air": Material("Air", {"C": 0.000124, "N": 0.755267, "O": 0.231781,
                            "Ar": 0.012827}, density=0.00120479, I=85.7),
    "pmma": Material("PMMA", "C5H8O2", density=1.19, I=74.0)
}