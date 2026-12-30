from pathlib import Path
from scipy.constants import physical_constants

DATA = Path(__file__).parent.parent.parent / 'data' # directory to data folders

# physical constants
EH = physical_constants["Hartree energy"][0] # in J
AMU = physical_constants["atomic mass constant"][0] # in kg
C = physical_constants['speed of light in vacuum'][0]*1e2 # in cm

# variables in LaTeX formatting
R = "$r$"
THETA = r"$\theta$"
E = "$E$"
EQ = r"$_\mathrm{eq}$"
V = r"$\tilde{\nu}$"

# units in LaTeX formatting
ANGSTROM = "Å"
DEGREE = "°"
HARTREE = r"E$_\mathrm{h}$"
WAVENUMBER = r"cm$^{-1}$"