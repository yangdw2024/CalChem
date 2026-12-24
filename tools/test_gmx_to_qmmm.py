"""Unit tests for the zero-dependency GROMACS-to-QM/MM splitter."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gmx_to_qmmm as g2q  # noqa: E402


_SAMPLE_GRO = """Water cluster
9
    1SOL     OW    1   0.000   0.000   0.000
    1SOL    HW1    2   0.076   0.059   0.000
    1SOL    HW2    3  -0.076   0.059   0.000
    2SOL     OW    4   0.300   0.000   0.000
    2SOL    HW1    5   0.376   0.059   0.000
    2SOL    HW2    6   0.224   0.059   0.000
    3SOL     OW    7   2.000   0.000   0.000
    3SOL    HW1    8   2.076   0.059   0.000
    3SOL    HW2    9   1.924   0.059   0.000
   5.00000   5.00000   5.00000
"""

_SAMPLE_TOP = """[ moleculetype ]
SOL 3

[ atoms ]
; nr type resnr residue atom cgnr charge mass
  1  OW   1     SOL     OW   1   -0.834  16.000
  2  HW   1     SOL     HW1  1    0.417   1.008
  3  HW   1     SOL     HW2  1    0.417   1.008
"""


class TestGmxToQmmm(unittest.TestCase):
    def test_neutral_group_cutoff_and_link_atom(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gro = root / "sys.gro"
            top = root / "sys.top"
            out_xyz = root / "qm.xyz"
            out_pc = root / "mm.pc"
            out_meta = root / "meta.json"
            gro.write_text(_SAMPLE_GRO, encoding="utf-8")
            top.write_text(_SAMPLE_TOP, encoding="utf-8")

            rc = g2q.main(
                [
                    "--gro", str(gro),
                    "--top", str(top),
                    "--qm-resids", "1",
                    "--cutoff", "5.0",
                    "--link-cutoff", "3.2",
                    "--out-xyz", str(out_xyz),
                    "--out-pc", str(out_pc),
                    "--out-meta", str(out_meta),
                ]
            )
            self.assertEqual(rc, 0)

            xyz_lines = out_xyz.read_text(encoding="utf-8").splitlines()
            self.assertEqual(xyz_lines[0], "3")
            self.assertTrue(xyz_lines[2].startswith("O "))

            pc_lines = out_pc.read_text(encoding="utf-8").splitlines()
            # Residue 2 (3 atoms) kept as whole neutral group; residue 3 (20 A away) excluded
            self.assertEqual(len(pc_lines), 3)
            total_q = sum(float(line.split()[3]) for line in pc_lines)
            self.assertAlmostEqual(total_q, 0.0, places=8)

            import json
            meta = json.loads(out_meta.read_text(encoding="utf-8"))
            self.assertEqual(meta["n_qm_atoms"], 3)
            self.assertEqual(meta["n_mm_atoms"], 3)
            self.assertEqual(meta["n_mm_groups_included"], 1)
            self.assertAlmostEqual(meta["total_mm_charge"], 0.0, places=8)
            self.assertGreaterEqual(len(meta["link_atoms"]), 1)

    def test_charge_table_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gro = root / "sys.gro"
            tbl = root / "q.txt"
            gro.write_text(_SAMPLE_GRO, encoding="utf-8")
            tbl.write_text("SOL:OW -0.8\nSOL:HW1 0.4\nSOL:HW2 0.4\n", encoding="utf-8")
            _, atoms, box = g2q.parse_gro(gro)
            qm, mm, _, meta = g2q.split_qm_mm(
                atoms,
                qm_resids=[1],
                cutoff_ang=5.0,
                charge_table=g2q.parse_charge_table(tbl),
                box=box,
            )
            self.assertEqual(len(qm), 3)
            self.assertEqual(len(mm), 3)
            self.assertAlmostEqual(meta["total_mm_charge"], 0.0, places=8)


if __name__ == "__main__":
    unittest.main()
