"""Lightweight zero-dependency ASE calculator bridge for CalChem.

Calls the native ``calchem_cli`` binary via standard MolSSI ``QCSchema`` JSON
(``--qcschema``) for single-point ``energy`` and ``forces`` (negative analytical
gradient). Falls back cleanly to a pure-stdlib base class when ``ase`` is not
installed, so unit tests and workflow scripts work without mandatory dependencies.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BOHR_TO_ANGSTROM: float = 0.529177210903
ANGSTROM_TO_BOHR: float = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV: float = 27.211386245988
HARTREE_PER_BOHR_TO_EV_PER_ANG: float = HARTREE_TO_EV / BOHR_TO_ANGSTROM

try:
    from ase.calculators.calculator import Calculator as _BaseCalculator
    from ase.calculators.calculator import all_changes as _ALL_CHANGES

    HAS_ASE = True
except ImportError:  # pragma: no cover - exercised when ASE is absent
    HAS_ASE = False
    _ALL_CHANGES = ("positions", "numbers", "cell", "pbc", "initial_charges", "initial_magmoms")

    class _BaseCalculator:  # type: ignore[no-redef]
        """Minimal stdlib fallback mirroring ASE's Calculator interface."""

        implemented_properties: List[str] = []

        def __init__(self, **kwargs: Any) -> None:
            self.parameters: Dict[str, Any] = dict(kwargs)
            self.results: Dict[str, Any] = {}
            self.atoms: Any = None

        def calculate(
            self,
            atoms: Any = None,
            properties: Optional[Sequence[str]] = None,
            system_changes: Sequence[str] = _ALL_CHANGES,
        ) -> None:
            if atoms is not None:
                self.atoms = atoms
            self.results = {}

        def get_potential_energy(self, atoms: Any = None) -> float:
            self.calculate(atoms=atoms, properties=["energy"])
            return float(self.results["energy"])

        def get_forces(self, atoms: Any = None) -> List[List[float]]:
            self.calculate(atoms=atoms, properties=["forces"])
            return self.results["forces"]


def resolve_calchem_binary(binary: Optional[str] = None) -> str:
    """Resolve ``calchem_cli`` from explicit argument, env var, or PATH."""
    if binary:
        p = Path(binary)
        if p.is_file():
            return str(p)
        found = shutil.which(binary)
        if found:
            return found
        raise FileNotFoundError(f"CalChem executable not found: {binary}")

    env_bin = os.environ.get("CALCHEM_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    for candidate in ("calchem_cli", "calchem_cli.exe", "calchem"):
        found = shutil.which(candidate)
        if found:
            return found

    raise FileNotFoundError(
        "Could not locate calchem_cli binary. Pass binary=..., set CALCHEM_BIN, "
        "or add calchem_cli to PATH."
    )


def _extract_symbols_and_positions(atoms: Any) -> Tuple[List[str], List[List[float]]]:
    """Extract chemical symbols and Cartesian positions (Angstrom)."""
    if hasattr(atoms, "get_chemical_symbols") and hasattr(atoms, "get_positions"):
        symbols = [str(s) for s in atoms.get_chemical_symbols()]
        raw_pos = atoms.get_positions()
        positions = [[float(c) for c in row] for row in raw_pos]
        return symbols, positions
    if isinstance(atoms, dict) and "symbols" in atoms and "positions" in atoms:
        symbols = [str(s) for s in atoms["symbols"]]
        positions = [[float(c) for c in row] for row in atoms["positions"]]
        return symbols, positions
    raise TypeError(
        "Unsupported atoms object; expected an ASE Atoms instance or "
        "dict with 'symbols' and 'positions' (Angstrom)."
    )


def build_qcschema_input(
    symbols: Sequence[str],
    positions_angstrom: Sequence[Sequence[float]],
    *,
    driver: str = "energy",
    method: str = "b3lyp",
    basis: str = "def2-svp",
    charge: int = 0,
    multiplicity: int = 1,
    keywords: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct a MolSSI QCSchema AtomicInput dict from Angstrom coordinates."""
    if len(symbols) != len(positions_angstrom):
        raise ValueError("symbols and positions_angstrom must have the same length")
    if driver not in ("energy", "gradient", "hessian"):
        raise ValueError(f"Unsupported QCSchema driver: {driver}")

    geom_bohr: List[float] = []
    for xyz in positions_angstrom:
        if len(xyz) != 3:
            raise ValueError(f"Each atomic position must have 3 coordinates, got {xyz}")
        geom_bohr.extend(float(c) * ANGSTROM_TO_BOHR for c in xyz)

    return {
        "schema_name": "qcschema_input",
        "schema_version": 1,
        "driver": driver,
        "model": {
            "method": method,
            "basis": basis,
        },
        "molecule": {
            "symbols": list(symbols),
            "geometry": geom_bohr,
            "molecular_charge": int(charge),
            "molecular_multiplicity": int(multiplicity),
        },
        "keywords": dict(keywords or {}),
    }


def parse_qcschema_output(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Parse a QCSchema AtomicResult dict into ASE-unit results (eV, eV/Ang)."""
    if payload.get("schema_name") != "qcschema_output":
        raise ValueError(f"Unexpected schema_name: {payload.get('schema_name')!r}")
    if not payload.get("success", False):
        err = payload.get("error", {})
        msg = err.get("error_message", "Unknown CalChem error") if isinstance(err, dict) else str(err)
        raise RuntimeError(f"CalChem QCSchema calculation failed: {msg}")

    results: Dict[str, Any] = {}
    props = payload.get("properties") or {}
    energy_eh = props.get("return_energy")
    driver = payload.get("driver", "energy")
    ret = payload.get("return_result")

    if energy_eh is None and driver == "energy" and isinstance(ret, (int, float)):
        energy_eh = float(ret)
    if isinstance(energy_eh, (int, float)):
        results["energy"] = float(energy_eh) * HARTREE_TO_EV
        results["energy_hartree"] = float(energy_eh)

    if driver == "gradient" and isinstance(ret, list):
        if len(ret) > 0 and isinstance(ret[0], list):
            flat = [float(v) for row in ret for v in row]
        else:
            flat = [float(v) for v in ret]
        if len(flat) % 3 != 0:
            raise ValueError(f"Gradient length {len(flat)} is not divisible by 3")
        forces: List[List[float]] = []
        for i in range(0, len(flat), 3):
            forces.append(
                [
                    -flat[i] * HARTREE_PER_BOHR_TO_EV_PER_ANG,
                    -flat[i + 1] * HARTREE_PER_BOHR_TO_EV_PER_ANG,
                    -flat[i + 2] * HARTREE_PER_BOHR_TO_EV_PER_ANG,
                ]
            )
        results["forces"] = forces
        results["gradient_hartree_per_bohr"] = flat

    results["properties"] = props
    results["provenance"] = payload.get("provenance", {})
    return results


class CalChemCalculator(_BaseCalculator):
    """ASE-compatible calculator invoking ``calchem_cli --qcschema``."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        *,
        method: str = "b3lyp",
        basis: str = "def2-svp",
        charge: int = 0,
        multiplicity: int = 1,
        binary: Optional[str] = None,
        threads: int = 8,
        gpu: bool = False,
        keywords: Optional[Dict[str, Any]] = None,
        extra_args: Optional[Sequence[str]] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            method=method,
            basis=basis,
            charge=charge,
            multiplicity=multiplicity,
            threads=threads,
            gpu=gpu,
            keywords=dict(keywords or {}),
            **kwargs,
        )
        self.binary = binary
        self.extra_args = list(extra_args or [])
        self.timeout = timeout

    def calculate(
        self,
        atoms: Any = None,
        properties: Optional[Sequence[str]] = None,
        system_changes: Sequence[str] = _ALL_CHANGES,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        if self.atoms is None:
            raise ValueError("No atoms provided to CalChemCalculator.calculate()")

        req_props = list(properties or ["energy"])
        driver = "gradient" if "forces" in req_props else "energy"
        symbols, positions = _extract_symbols_and_positions(self.atoms)

        kw = dict(self.parameters.get("keywords") or {})
        kw.setdefault("threads", int(self.parameters["threads"]))
        if self.parameters.get("gpu"):
            kw.setdefault("gpu", True)

        qc_in = build_qcschema_input(
            symbols,
            positions,
            driver=driver,
            method=str(self.parameters["method"]),
            basis=str(self.parameters["basis"]),
            charge=int(self.parameters["charge"]),
            multiplicity=int(self.parameters["multiplicity"]),
            keywords=kw,
        )

        exe = resolve_calchem_binary(self.binary)
        with tempfile.TemporaryDirectory(prefix="calchem_ase_") as tmpdir:
            in_path = Path(tmpdir) / "input.json"
            out_path = Path(tmpdir) / "output.json"
            in_path.write_text(json.dumps(qc_in, indent=2), encoding="utf-8")

            cmd = [exe, "--qcschema", str(in_path), "--out", str(out_path)]
            if self.parameters.get("gpu"):
                cmd.append("--gpu")
            cmd.extend(["--threads", str(int(self.parameters["threads"]))])
            cmd.extend(self.extra_args)

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"calchem_cli exited with code {proc.returncode}:\n{proc.stderr.strip()}"
                )
            raw_text = out_path.read_text(encoding="utf-8") if out_path.is_file() else proc.stdout
            payload = json.loads(raw_text)

        self.results.update(parse_qcschema_output(payload))
