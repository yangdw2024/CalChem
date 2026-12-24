#!/usr/bin/env python3
"""Zero-dependency GROMACS (.gro + .top/.itp or charge table) to CalChem QM/MM splitter.

Splits a solvated or condensed-phase GROMACS structure into:
- QM region ``.xyz`` (Angstrom)
- MM electrostatic-embedding point-charge ``.pc`` (``x y z q`` in Angstrom & e),
  directly consumable by ``calchem_cli --point-charges <file.pc>``
- Optional JSON metadata sidecar describing neutral-group cutoff decisions and
  boundary link-atom annotations.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

NM_TO_ANGSTROM: float = 10.0

_TWO_LETTER_ELEMENTS = {
    "CL", "BR", "SI", "FE", "CU", "ZN", "SE", "SN", "PT", "IR", "MG", "NA", "CA", "LI", "AL", "TI",
}


@dataclass(frozen=True)
class GroAtom:
    index: int          # 1-based global atom index
    resid: int          # residue number from .gro
    resname: str        # residue name from .gro
    atomname: str       # atom name from .gro
    element: str        # inferred chemical element symbol
    x_ang: float
    y_ang: float
    z_ang: float


@dataclass(frozen=True)
class LinkAtomAnnotation:
    qm_atom_index: int
    mm_atom_index: int
    distance_ang: float
    position_ang: Tuple[float, float, float]
    scale: float


def infer_element(atomname: str) -> str:
    """Infer a standard chemical element symbol from a GROMACS atom name."""
    cleaned = re.sub(r"[^A-Za-z]", "", atomname).upper()
    if not cleaned:
        return "C"
    if len(cleaned) >= 2 and cleaned[:2] in _TWO_LETTER_ELEMENTS:
        return cleaned[:2].capitalize()
    return cleaned[0]


def parse_gro(path: Path) -> Tuple[str, List[GroAtom], Optional[Tuple[float, float, float]]]:
    """Parse a GROMACS .gro coordinate file into Angstrom coordinates."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"Invalid .gro file (too few lines): {path}")
    title = lines[0].strip()
    n_atoms = int(lines[1].strip())
    atoms: List[GroAtom] = []
    for idx in range(n_atoms):
        line = lines[2 + idx]
        if len(line) < 44:
            raise ValueError(f"Truncated .gro atom line {idx + 3}: {line!r}")
        resid = int(line[0:5].strip())
        resname = line[5:10].strip()
        atomname = line[10:15].strip()
        x_ang = float(line[20:28].strip()) * NM_TO_ANGSTROM
        y_ang = float(line[28:36].strip()) * NM_TO_ANGSTROM
        z_ang = float(line[36:44].strip()) * NM_TO_ANGSTROM
        atoms.append(
            GroAtom(
                index=idx + 1,
                resid=resid,
                resname=resname,
                atomname=atomname,
                element=infer_element(atomname),
                x_ang=x_ang,
                y_ang=y_ang,
                z_ang=z_ang,
            )
        )
    box: Optional[Tuple[float, float, float]] = None
    if len(lines) > 2 + n_atoms:
        parts = lines[2 + n_atoms].split()
        if len(parts) >= 3:
            box = (
                float(parts[0]) * NM_TO_ANGSTROM,
                float(parts[1]) * NM_TO_ANGSTROM,
                float(parts[2]) * NM_TO_ANGSTROM,
            )
    return title, atoms, box


def parse_charges_from_top_or_itp(path: Path) -> Dict[Tuple[str, str], float]:
    """Extract ``(resname, atomname) -> partial_charge`` from a GROMACS .top/.itp file.

    Follows simple ``#include "..."`` directives relative to the file directory.
    """
    charges: Dict[Tuple[str, str], float] = {}
    visited: Set[Path] = set()

    def _walk(fp: Path) -> None:
        resolved = fp.resolve()
        if resolved in visited or not resolved.is_file():
            return
        visited.add(resolved)
        section = ""
        for raw in resolved.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            inc = re.match(r'^#include\s+"([^"]+)"', line)
            if inc:
                _walk(resolved.parent / inc.group(1))
                continue
            if line.startswith("#"):
                continue
            sec = re.match(r"^\[\s*(\w+)\s*\]$", line)
            if sec:
                section = sec.group(1).lower()
                continue
            if section == "atoms":
                cols = line.split()
                if len(cols) >= 7:
                    try:
                        resname = cols[3]
                        atomname = cols[4]
                        q = float(cols[6])
                        charges[(resname, atomname)] = q
                    except ValueError:
                        continue

    _walk(path)
    return charges


def parse_charge_table(path: Path) -> Dict[str, float]:
    """Parse a simple whitespace-separated charge table: ``atom_index charge`` or ``res:atom charge``."""
    out: Dict[str, float] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].split(";", 1)[0].strip()
        if not line:
            continue
        cols = line.split()
        if len(cols) >= 2:
            out[cols[0]] = float(cols[1])
    return out


def _min_image_dist(
    a: GroAtom,
    b: GroAtom,
    box: Optional[Tuple[float, float, float]] = None,
) -> float:
    dx = b.x_ang - a.x_ang
    dy = b.y_ang - a.y_ang
    dz = b.z_ang - a.z_ang
    if box is not None:
        lx, ly, lz = box
        if lx > 0.0:
            dx -= lx * round(dx / lx)
        if ly > 0.0:
            dy -= ly * round(dy / ly)
        if lz > 0.0:
            dz -= lz * round(dz / lz)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _group_by_residue(atoms: Sequence[GroAtom]) -> List[List[GroAtom]]:
    """Group consecutive atoms sharing ``(resid, resname)`` into neutral residue groups."""
    groups: List[List[GroAtom]] = []
    for atom in atoms:
        if groups and groups[-1][0].resid == atom.resid and groups[-1][0].resname == atom.resname:
            groups[-1].append(atom)
        else:
            groups.append([atom])
    return groups


def split_qm_mm(
    atoms: Sequence[GroAtom],
    *,
    qm_resids: Optional[Iterable[int]] = None,
    qm_indices: Optional[Iterable[int]] = None,
    cutoff_ang: float = 12.0,
    top_charges: Optional[Dict[Tuple[str, str], float]] = None,
    charge_table: Optional[Dict[str, float]] = None,
    box: Optional[Tuple[float, float, float]] = None,
    link_cutoff_ang: float = 0.0,
    link_scale: float = 0.72,
) -> Tuple[List[GroAtom], List[Tuple[GroAtom, float]], List[LinkAtomAnnotation], Dict[str, object]]:
    """Split atoms into QM region, neutral-group cutoff MM point charges, and optional link atoms."""
    qm_resid_set = set(qm_resids or [])
    qm_idx_set = set(qm_indices or [])
    if not qm_resid_set and not qm_idx_set:
        raise ValueError("Specify at least one QM residue (--qm-resids) or QM atom index (--qm-indices)")

    qm_atoms: List[GroAtom] = []
    mm_candidates: List[GroAtom] = []
    for a in atoms:
        if a.resid in qm_resid_set or a.index in qm_idx_set:
            qm_atoms.append(a)
        else:
            mm_candidates.append(a)

    if not qm_atoms:
        raise ValueError("QM selection matched zero atoms")

    def _lookup_charge(atom: GroAtom) -> float:
        if charge_table:
            if str(atom.index) in charge_table:
                return charge_table[str(atom.index)]
            key = f"{atom.resname}:{atom.atomname}"
            if key in charge_table:
                return charge_table[key]
        if top_charges:
            key_t = (atom.resname, atom.atomname)
            if key_t in top_charges:
                return top_charges[key_t]
        raise KeyError(
            f"Missing partial charge for atom {atom.index} ({atom.resname}:{atom.atomname})"
        )

    # Neutral-group cutoff: include an entire MM residue group if ANY of its atoms is within cutoff_ang
    mm_selected: List[Tuple[GroAtom, float]] = []
    groups = _group_by_residue(mm_candidates)
    included_groups = 0
    total_mm_charge = 0.0
    for grp in groups:
        keep = any(
            _min_image_dist(ga, qa, box) <= cutoff_ang
            for ga in grp
            for qa in qm_atoms
        )
        if not keep:
            continue
        included_groups += 1
        for ga in grp:
            q = _lookup_charge(ga)
            mm_selected.append((ga, q))
            total_mm_charge += q

    link_atoms: List[LinkAtomAnnotation] = []
    if link_cutoff_ang > 0.0:
        for qa in qm_atoms:
            for ma, _q in mm_selected:
                d = _min_image_dist(qa, ma, box)
                if 0.1 < d <= link_cutoff_ang:
                    lx = qa.x_ang + link_scale * (ma.x_ang - qa.x_ang)
                    ly = qa.y_ang + link_scale * (ma.y_ang - qa.y_ang)
                    lz = qa.z_ang + link_scale * (ma.z_ang - qa.z_ang)
                    link_atoms.append(
                        LinkAtomAnnotation(
                            qm_atom_index=qa.index,
                            mm_atom_index=ma.index,
                            distance_ang=d,
                            position_ang=(lx, ly, lz),
                            scale=link_scale,
                        )
                    )

    meta: Dict[str, object] = {
        "n_qm_atoms": len(qm_atoms),
        "n_mm_atoms": len(mm_selected),
        "n_mm_groups_included": included_groups,
        "n_mm_groups_total": len(groups),
        "cutoff_ang": cutoff_ang,
        "total_mm_charge": round(total_mm_charge, 8),
        "link_atoms": [
            {
                "qm_atom_index": la.qm_atom_index,
                "mm_atom_index": la.mm_atom_index,
                "distance_ang": round(la.distance_ang, 5),
                "position_ang": [round(c, 6) for c in la.position_ang],
                "scale": la.scale,
            }
            for la in link_atoms
        ],
    }
    return qm_atoms, mm_selected, link_atoms, meta


def write_xyz(path: Path, atoms: Sequence[GroAtom], comment: str = "QM region from gmx_to_qmmm") -> None:
    lines = [str(len(atoms)), comment]
    for a in atoms:
        lines.append(f"{a.element:2s} {a.x_ang:16.8f} {a.y_ang:16.8f} {a.z_ang:16.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pc(path: Path, mm_charges: Sequence[Tuple[GroAtom, float]]) -> None:
    """Write ``x y z q`` point-charge file (Angstrom, e) for ``calchem_cli --point-charges``."""
    lines = []
    for a, q in mm_charges:
        lines.append(f"{a.x_ang:16.8f} {a.y_ang:16.8f} {a.z_ang:16.8f} {q:14.8f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _parse_int_ranges(spec: str) -> List[int]:
    out: List[int] = []
    for token in spec.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            out.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            out.append(int(tok))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Split GROMACS .gro + .top/.itp/charge-table into CalChem QM .xyz and MM .pc"
    )
    parser.add_argument("--gro", required=True, type=Path, help="Input GROMACS .gro file")
    parser.add_argument("--top", type=Path, help="GROMACS .top/.itp topology with [ atoms ] charges")
    parser.add_argument("--charges", type=Path, help="Fallback charge table (atom_index or RES:ATOM charge)")
    parser.add_argument("--qm-resids", default="", help="Comma-separated QM residue ids/ranges (e.g. 1 or 1-2,5)")
    parser.add_argument("--qm-indices", default="", help="Comma-separated 1-based QM atom indices/ranges")
    parser.add_argument("--cutoff", type=float, default=12.0, help="Neutral-group cutoff radius in Angstrom")
    parser.add_argument("--link-cutoff", type=float, default=0.0, help="Optional QM-MM covalent bond cutoff for Link-Atom annotation (Angstrom)")
    parser.add_argument("--link-scale", type=float, default=0.72, help="Fractional position for H link atoms along QM-MM bond")
    parser.add_argument("--out-xyz", required=True, type=Path, help="Output QM .xyz path")
    parser.add_argument("--out-pc", required=True, type=Path, help="Output MM .pc path")
    parser.add_argument("--out-meta", type=Path, help="Optional JSON metadata output path")
    args = parser.parse_args(argv)

    title, atoms, box = parse_gro(args.gro)
    top_q = parse_charges_from_top_or_itp(args.top) if args.top else None
    tbl_q = parse_charge_table(args.charges) if args.charges else None
    qm_resids = _parse_int_ranges(args.qm_resids) if args.qm_resids else []
    qm_indices = _parse_int_ranges(args.qm_indices) if args.qm_indices else []

    qm_atoms, mm_charges, _links, meta = split_qm_mm(
        atoms,
        qm_resids=qm_resids,
        qm_indices=qm_indices,
        cutoff_ang=args.cutoff,
        top_charges=top_q,
        charge_table=tbl_q,
        box=box,
        link_cutoff_ang=args.link_cutoff,
        link_scale=args.link_scale,
    )
    args.out_xyz.parent.mkdir(parents=True, exist_ok=True)
    args.out_pc.parent.mkdir(parents=True, exist_ok=True)
    write_xyz(args.out_xyz, qm_atoms, comment=f"QM region from {args.gro.name} ({title})")
    write_pc(args.out_pc, mm_charges)
    if args.out_meta:
        args.out_meta.parent.mkdir(parents=True, exist_ok=True)
        args.out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
