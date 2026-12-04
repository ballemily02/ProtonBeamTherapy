import numpy as np

# Initialise the Proton Beam class

class ProtonBeam:
    # Assign values to each property and initialise the starting state.
    def __init__(self,
        E=0.0,
        px=0.0,
        py=0.0,
        pz=0.0,
        x_deviation=0.0,
        y_deviation=0.0,
        x_theta_deviation=0.0,
        y_theta_deviation=0.0,
        proton_no = 0.0):

        self._proton = np.array([E,px,py,pz,x_deviation,y_deviation,x_theta_deviation,y_theta_deviation,proton_no], dtype=float)

    # Define the initial positions, where the proton starts.
    # A Gaussian fit is used for x and y.
    # There is an assumption that most protons would be near the centre decreasing in number further out.
    # Random value gaussian fit is used around the centre 0.
   
    def positions(self):
        loc = 0
        size = int(self._proton[8])
        x = np.random.normal(loc,
            self._proton[4],
            size
        )
        y = np.random.normal(loc,
            self._proton[5],
            size
        )
        z = np.zeros(size)
        initial_position = np.column_stack((x,y,z))
        return initial_position

    # Define the initial directions
    # A deviation of angle theta is prevelant for both x and y axis' in Radians.
    # The proton is assumed to travel along the z axis.

    def directions(self):
        # Generate a value for the angle.
        loc = 0
        size = int(self._proton[8])
        x_theta = np.random.normal(loc,
            self._proton[6],
            size)
        y_theta = np.random.normal(loc,
            self._proton[7],
            size)
        # Convert to direction relative to the z direction.
        d_x = np.tan(x_theta)
        d_y = np.tan(y_theta)
        d_z = np.ones(size)
        direction = np.column_stack((d_x,d_y,d_z))
        return direction

    # Define the initial energies
    def energies(self):
        # Total Energy = Rest Energy + Kinetic Energy
        rest_energy = 938.27208943 # MeV (found out: https://physics.nist.gov/cgi-bin/cuu/Value?mpc2mev)
        p = np.sqrt((self._proton[1])**2 + (self._proton[2])**2 + (self._proton[3])**2)
        E_total = np.sqrt((p)**2 + (rest_energy)**2)
        kinetic_energy = E_total - rest_energy
        return kinetic_energy

    # Add and return the attributes to the Proton Beam

    # Energy
    @property
    def E(self):
        """Return energy of the proton beam."""
        return self._proton[0]
    @E.setter
    def E(self, value):
        """Set the energy."""
        self._proton[0] = value

    # px
    @property
    def px(self):
        """Return momentum in x direction."""
        return self._proton[1]
    @px.setter
    def px(self, value):
        """Set the momentum in y direction."""
        self._proton[1] = value

    # py
    @property
    def py(self):
        """Return momentum in y direction."""
        return self._proton[2]
    @py.setter
    def py(self, value):
        """Set the momentum in y direction."""
        self._proton[2] = value

    # pz
    @property
    def pz(self):
        """Return momentum in z direction."""
        return self._proton[3]
    @pz.setter
    def pz(self, value):
        """Set the momentum in z direction."""
        self._proton[3] = value

    # Standard deviation in x direction
    @property
    def x_deviation(self):
        """Return the standard deviation in x direction."""
        return self._proton[4]
    @x_deviation.setter
    def x_deviation(self, value):
        """Set the standard deviation in x direction."""
        self._proton[4] = value

    # Standard deviation in y direction
    @property
    def y_deviation(self):
        """Return the standard deviation in y direction."""
        return self._proton[5]
    @y_deviation.setter
    def y_deviation(self, value):
        """Set the standard deviation in y direction."""
        self._proton[5] = value

    # Standard deviation of theta in x direction
    @property
    def x_theta_deviation(self):
        """Return the standard deviation of theta in x direction."""
        return self._proton[6]
    @x_theta_deviation.setter
    def x_theta_deviation(self, value):
        """Set the standard deviation of theta in x direction."""
        self._proton[6] = value

    # Standard deviation of theta in y direction
    @property
    def y_theta_deviation(self):
        """Return the standard deviation of theta in y direction."""
        return self._proton[7]
    @y_theta_deviation.setter
    def y_theta_deviation(self, value):
        """Set the standard deviation of theta in y direction."""
        self._proton[7] = value

    # Number of Protons
    @property
    def proton_no(self):
        """Return the number of protons."""
        return self._proton[8]
    @proton_no.setter
    def proton_no(self, value):
        """Set the number of protons."""
        self._proton[8] = value
        
    # Return a printable format of the variables
    def __str__(self):
        return f"""Proton Beam Values
        
Energy: {self.E}
px: {self.px}
py: {self.py}
pz: {self.pz}
Sigma x: {self.x_deviation}
Sigma y: {self.y_deviation}
Sigma x theta: {self.x_theta_deviation}
Sigma y theta: {self.y_theta_deviation}
Number of Protons: {self.proton_no}"""

