import numpy as np

from ase import units, Atoms


def nose_mass(temperature, ndof, t0, L):
    '''Suggested Nosé thermostat mass in eV fs².'''
    qtmp = (t0 * 1E-15 / np.pi / 2) ** 2 * 2 * ndof * units.kB * temperature * units._e
    return qtmp * (1E+15 * units.fs) ** 2 / units._e


def cnt_dof(atoms):
    '''Count the unconstrained degrees of freedom.'''
    if atoms.constraints:
        from ase.constraints import FixAtoms, FixScaled, FixedPlane, FixedLine
        sflags = np.zeros((len(atoms), 3), dtype=bool)
        for constr in atoms.constraints:
            if isinstance(constr, FixScaled):
                sflags[constr.a] = constr.mask
            elif isinstance(constr, FixAtoms):
                sflags[constr.index] = [True, True, True]
            elif isinstance(constr, FixedPlane):
                mask = np.all(np.abs(np.cross(constr.dir, atoms.cell)) < 1e-5, axis=1)
                if sum(mask) != 1:
                    raise RuntimeError('FixedPlane direction must be parallel with one cell axis')
                sflags[constr.a] = mask
            elif isinstance(constr, FixedLine):
                mask = np.all(np.abs(np.cross(constr.dir, atoms.cell)) < 1e-5, axis=1)
                if sum(mask) != 1:
                    raise RuntimeError('FixedLine direction must be parallel with one cell axis')
                sflags[constr.a] = ~mask
        return np.sum(~sflags)
    return len(atoms) * 3 - 3


def get_nose_q(atoms: Atoms, unit="fs", temperature=300, frequency=40):
    t0 = 1000 * 33.3564095198152 / frequency if unit == "cm-1" else frequency
    return nose_mass(temperature, cnt_dof(atoms), t0, np.linalg.norm(atoms.cell, axis=1)[0])
