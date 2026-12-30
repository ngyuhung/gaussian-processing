import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pathlib import Path
from rdkit import Chem
from collections import Counter
from numpy.typing import NDArray
from .settings import *

class A2B():
    """
    Geometric, energetic, physical and vibrational properties of a A2B molecule (C2v or Dinfh).

    Args:
        folder: Folder name of Gaussian .out files for the molecule.
        formula: Molecular formula (in LaTeX formatting).
        a: Elemental symbol of atom A (terminal).
        b: Elemental symbol of atom B (central).
        m_a: Monoisotopic mass of atom A (in amu or kg with "_si").
        m_b: Monoisotopic mass of atom B (in amu or kg with "_si").
        df: Dataframe of bond lengths, bond angles, atomic coordinates and energies.
        df_length: Dataframe of energy vs bond length at the equilibrium bond angle.
        df_angle: Dataframe of energy vs bond angle at the equilibrium bond length.
        k_stretch: Fitted harmonic force constant for the symmetric stretch vibrational mode (in Eh/Å^2 or J/m^2 with "_si").
        k_bend: Fitted harmonic force constant for the bending vibrational mode (in Eh/deg^2 or J/rad^2 with "_si").
        e0_stretch: Fitted energy minimum of the symmetric stretch vibrational mode potential energy curve (in Eh).
        e0_bend: Fitted energy minimum of the bending vibrational mode potential energy curve (in Eh).
        eq_length: Equilibrium A-B bond length (in Å, or m with "_si").
        eq_angle: Equilibrium A-B-A bond angle (in degrees, or radians with "_si").
        v_stretch: Vibrational frequency of the symmetric stretch vibrational mode (in cm-1).
        v_bend: Vibrational frequency of the bending vibrational mode (in cm-1).
        r2threshold_stretch: coefficient of determination threshold for harmonic fitting of the symmetric stretch vibrational mode.
        r2threshold_bend: coefficient of determination threshold for harmonic fitting of the bending vibrational mode.
    """

    def __init__(self, folder: str | Path, r2threshold_stretch: float=0.995, r2threshold_bend: float=0.995) -> None:
        self.folder = Path(DATA/folder)
        self.df = pd.DataFrame(columns=["length", "angle", "coords", "energy"])
        self._read()

        eq = self.df.loc[self.df["energy"].idxmin()] # entry with the minimum energy
        self.eq_length, self.eq_angle = eq["length"], eq["angle"]
        self.df_length = self.df[self.df["angle"] == self.eq_angle] # energy vs bond lengh at the equilibrium bond angle
        self.df_angle = self.df[self.df["length"] == self.eq_length] # energy vs bond angle at the equilibrium bond length

        # vibrational fitting
        self.k_stretch, self.eq_length, self.e0_stretch = A2B._fit(self.df_length["length"], self.df_length["energy"], self.eq_length, r2threshold_stretch)
        self.k_bend, self.eq_angle, self.e0_bend= A2B._fit(self.df_angle["angle"], self.df_angle["energy"], self.eq_angle, r2threshold_bend)

        # convert to si units
        self.k_stretch_si = self.k_stretch*EH/(1e-10)**2 # Eh/Å^2 to J/m^2
        self.k_bend_si = self.k_bend*EH/(np.pi/180)**2 # Eh/deg^2 to J/rad^2
        self.eq_length_si = self.eq_length*1e-10 # Å to m
        self.eq_angle_si = self.eq_angle*np.pi/180 # degrees to radians

        self.m_a_si = self.m_a*AMU # amu to kg
        self.m_b_si = self.m_b*AMU
        
        const = (1/(2*np.pi*C))

        self.v_stretch = const*np.sqrt((self.k_stretch_si/2)*(1/self.m_a_si + (1+np.cos(self.eq_angle_si))/self.m_b_si)) # in cm-1
        self.v_bend = const*np.sqrt((2*self.k_bend_si/self.eq_length_si**2)*(1/self.m_a_si + (1-np.cos(self.eq_angle_si))/self.m_b_si))

    def _read(self) -> None:
        """Goes through all .out files in the folder and extracts the atomic coordinates and energy, also finds the molecular formula."""
        pt = Chem.GetPeriodicTable() # for elemental symbols and monoisotopic masses
        elements = Counter()
        first = True # this is the first file
        for file in self.folder.glob("*.out"):
            coords = [[] for _ in range(3)] # list of atomic coordinates
            check_coords = False
            with file.open() as f:
                for line in f:
                    if "Input orientation" in line:
                        check_coords = True # prepare to check for atom coordinates
                        skip = 0 # keep track of how many lines have been skipped
                        atom = 0 # keep track of which atom to read for
                    elif check_coords:
                        if skip == 4: # after skipping 4 lines after "Input orientation"
                            for i in range(3):
                                coords[atom].append(float(line.split()[i+3])) # add x, y, z coordinates in Å
                            if first:
                                elements[pt.GetElementSymbol(int(line.split()[1]))] += 1 # add elemental symbol
                            if atom == 2:
                                check_coords = False # stop checking for atom coordinates
                                self.a = next(e for e, n in elements.items() if n == 2)
                                self.b = next(e for e, n in elements.items() if n == 1)
                                self.formula = f"{self.a}$_2${self.b}"
                                self.m_a = pt.GetMostCommonIsotopeMass(self.a) # in amu
                                self.m_b = pt.GetMostCommonIsotopeMass(self.b)
                                first = False # stop checking for elements for subsequent files
                            else:
                                atom += 1
                        else:
                            skip += 1
                    elif "SCF Done" in line:
                        energy = float(line.split()[4]) # check for energies in Eh
            r = self.length(coords, 0, 1).round(4) # in Å, round to reduce PES plotting artifacts
            theta = self.angle(coords, 1, 0, 2).round(2) # in degrees
            self.df.loc[len(self.df)] = [r, theta, coords, energy]
        self.df = self.df.sort_values(["length", "angle"], ignore_index=True)

    @staticmethod
    def _harmonic(x: list | NDArray, k: float, x_eq: float, e0: float) -> NDArray:
        """Harmonic (quadratic) potential."""
        x = np.asarray(x, dtype=float)
        return 0.5*k*(x-x_eq)**2 + e0

    @staticmethod
    def _fit(x: list | NDArray, y: list | NDArray, x_eq: float, r2threshold: float=0.995) -> tuple[float, float, float]:
        """Harmonic (quadratic) potential fitting to find the force constant."""
        r2 = 0
        k = 1
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        half_width = np.abs(x-x_eq).max() # half-width of the fitting range
        while True:
            mask = np.abs(x-x_eq) <= half_width
            if mask.sum() < 3: # less than 3 points remaining
                raise RuntimeError("No good fit found before running out of points")
            x_fit, y_fit = x[mask], y[mask]
            try:
                (k, x_eq, e0), pcov = curve_fit(A2B._harmonic, x_fit, y_fit, p0=[k, x_eq, y_fit.min()])
                res = y_fit - A2B._harmonic(x_fit, k, x_eq, e0) # residuals
                r2 = 1 - (np.sum(res**2)/np.sum((y_fit-y_fit.mean())**2)) # sum of squares residuals/total sum of squares
                if r2 >= r2threshold:
                    return k, x_eq, e0
            except Exception as e: # fitting failed
                pass
            half_width *= 0.5 # shrink the fitting range

    @staticmethod
    def _vib_plot(x: list | NDArray, y: list | NDArray, k: float, x_eq: float, e0: float, v: float, x_dp: int, 
                  xlabel: str, ylabel: str, xunit: str, yunit: str, kunit: str, title: str) -> None:
        """Plot of 1D potential energy curve data points and harmonic/quadratic fit."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        x_fit = np.linspace(x.min(), x.max(), 100)
        y_fit = A2B._harmonic(x_fit, k, x_eq, e0)

        fig, ax = plt.subplots(figsize=(8, 6), dpi=400, constrained_layout=True)
        ax.scatter(x, y, marker="x", color="black", s=16, linewidths=0.7, label="Raw data") # plot raw data
        ax.plot(x_fit, y_fit, color="black", linewidth=1, label=rf"Fit: $k_{{{xlabel[1:-1]}}}$ = {A2B._scinum(k, 3)} {kunit}") # plot fit
        ax.axvline(x=x_eq, color='black', linewidth=1, linestyle='--', alpha=0.2,
                   label=f"{xlabel}{EQ} = {x_eq:.{x_dp}f}{"" if xunit==DEGREE else " "}{xunit}") # plot equivalence point

        # make the tick marks align with the start and end of the axis
        xscale = np.diff(ax.get_xticks())[0]
        yscale = np.diff(ax.get_yticks())[0]
        xmin = np.floor((x_fit.min()-0.1*xscale)/xscale)*xscale
        xmax = np.ceil((x_fit.max()+0.1*xscale)/xscale)*xscale
        ymin = np.floor((y_fit.min()-0.3*yscale)/yscale)*yscale
        ymax = np.ceil((y_fit.max()+0.3*yscale)/yscale)*yscale
        ax.set_xlim(xmin, xmax)
        ax.set_xticks(np.arange(xmin, xmax+abs(1e-10*xmax), xscale))
        ax.set_ylim(ymin, ymax)
        ax.set_yticks(np.arange(ymin, ymax+abs(1e-10*ymax), yscale))

        plt.xlabel(f"{xlabel} / {xunit}")
        plt.ylabel(f"{ylabel} / {yunit}")
        plt.title(title)
        ax.plot([], [], " ", label=f"{V}$_{{{xlabel[1:-1]}}}$ = {v:.0f} {WAVENUMBER}") # include the vibrational frequency in the legend
        plt.legend(loc="upper left")
        plt.show()

    def stretch_plot(self) -> None:
        """Plot the 1D potential energy curve for the (approximate) symmetric stretch vibrational mode."""        
        A2B._vib_plot(self.df_length["length"], self.df_length["energy"], self.k_stretch, self.eq_length, self.e0_stretch, self.v_stretch,
                      x_dp=3, xlabel=R, ylabel=E, xunit=ANGSTROM, yunit=HARTREE, kunit=f"{HARTREE} {ANGSTROM}$^{{-2}}$",
                      title=f"Potential energy curve for the symmetric stretch vibrational mode of {self.formula}")

    def bend_plot(self) -> None:
        """Plot the 1D potential energy curve for the (approximate) bending vibrational mode."""
        A2B._vib_plot(self.df_angle["angle"], self.df_angle["energy"], self.k_bend, self.eq_angle, self.e0_bend, self.v_bend,
                      x_dp=1, xlabel=THETA, ylabel=E, xunit=DEGREE, yunit=HARTREE, kunit=f"{HARTREE} {DEGREE}$^{{-2}}$",
                      title=f"Potential energy curve for the bending vibrational mode of {self.formula}")
    
    def pes(self, emin: float | None=None, emax: float | None=None) -> None:
        """Plot the 2D potential energy surface against bond length and bond angle."""
        if emin == None:
            emin = min(self.df["energy"])
        if emax == None:
            emax = max(self.df["energy"])
        df_length = self.df_length[self.df_length["energy"].between(emin, emax)] # crop the df
        df_angle = self.df_angle[self.df_angle["energy"].between(emin, emax)]

        fig = plt.figure(figsize=(12, 9), dpi=400)
        ax = fig.add_subplot(111, projection="3d")

        ax.plot(df_length["length"], df_length["angle"], df_length["energy"], # cross section at equilibrium bond angle
                color="black", linewidth=1, zorder=10, axlim_clip=True, 
                label=rf"{THETA}{EQ} = {self.eq_angle:.1f}{DEGREE}")
        ax.plot(df_angle["length"], df_angle["angle"], df_angle["energy"], # cross section at equilibrium bond length
                color="black", linewidth=1, linestyle="--", zorder=10, axlim_clip=True, 
                label=rf"{R}{EQ} = {self.eq_length:.3f} {ANGSTROM}") 
        
        surf = ax.plot_trisurf(self.df["length"], self.df["angle"], self.df["energy"], 
                               cmap='plasma', linewidth=0.1, antialiased=True,
                               vmin=emin, vmax=emax, axlim_clip=True)
        cbar = fig.colorbar(surf, shrink=0.5, aspect=10)
        
        cbar.set_label(f"{E} / {HARTREE}", rotation=90)
        ax.set_xlabel(f"{R} / {ANGSTROM}")
        ax.set_ylabel(f"{THETA} / {DEGREE}")
        ax.set_zlim(emin, emax)
        ax.tick_params(axis="z", pad=8)
        
        fig.suptitle(f'Potential energy surface against bond length and bond angle for {self.formula}', y=0.85)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), bbox_transform=cbar.ax.transAxes)#, bbox_to_anchor=(1.1, 0.0))
        plt.show()

    @staticmethod
    def length(coords: list, i: int, j: int) -> float:
        """Bond length in angstrom between coords i and j."""
        r1 = np.array(coords[i])
        r2 = np.array(coords[j])
        return np.linalg.norm(r1 - r2)

    @staticmethod
    def angle(coords: list, i: int, j: int, k: int) -> float:
        """Bond angle of i-j-k in degrees (atom j being the vertex)."""
        r1 = np.array(coords[i])
        r2 = np.array(coords[j])
        r3 = np.array(coords[k])
        v1 = r1 - r2
        v2 = r3 - r2
        cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        return np.degrees(np.arccos(cos_theta))

    @staticmethod
    def _scinum(num: float, dp: int) -> str:
        """Rounds a number to the specified dp and in scientific notation."""
        numstr = f"{num:.{dp}e}"
        val = float(numstr.split("e")[0])
        exp = int(numstr.split("e")[1])
        if abs(exp) <= 3:
            return f"${val:.3f}$" # just round without exponent
        else:
            return rf"${val:.{dp}f} \times 10^{{{exp}}}$" # scientific notation with exponent