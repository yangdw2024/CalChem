# `calchem-ase` — Zero-Dependency ASE Calculator Bridge

Lightweight stdlib-only Python wrapper exposing `CalChemCalculator` for ASE workflows by calling `calchem_cli --qcschema <input.json>`.

- Inherits `ase.calculators.calculator.Calculator` automatically when `ase` is installed.
- Falls back cleanly to a pure-stdlib base class when `ase` is absent.
- Converts coordinates (Å ↔ Bohr), energies (Hartree ↔ eV), and forces (`-gradient` Hartree/Bohr ↔ eV/Å).

## Quick Example

```python
from calchem_ase import CalChemCalculator

calc = CalChemCalculator(method="b3lyp", basis="def2-svp", threads=8, gpu=True)
atoms.calc = calc
energy_ev = atoms.get_potential_energy()
forces_ev_ang = atoms.get_forces()
```

## Tests

```bash
python -m unittest tools/calchem-ase/test_calchem_ase.py
```
