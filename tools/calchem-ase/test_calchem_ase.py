"""Unit tests for the zero-dependency CalChem ASE calculator bridge."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import calchem_ase as ca  # noqa: E402


class TestCalChemAseBridge(unittest.TestCase):
    def test_build_qcschema_input_units_and_fields(self) -> None:
        qc = ca.build_qcschema_input(
            ["O", "H", "H"],
            [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]],
            driver="gradient",
            method="pbe",
            basis="def2-svp",
            charge=0,
            multiplicity=1,
            keywords={"grid": "fine"},
        )
        self.assertEqual(qc["schema_name"], "qcschema_input")
        self.assertEqual(qc["driver"], "gradient")
        self.assertEqual(qc["model"], {"method": "pbe", "basis": "def2-svp"})
        self.assertEqual(qc["molecule"]["symbols"], ["O", "H", "H"])
        self.assertEqual(len(qc["molecule"]["geometry"]), 9)
        self.assertAlmostEqual(
            qc["molecule"]["geometry"][4], 0.757 * ca.ANGSTROM_TO_BOHR, places=8
        )
        self.assertEqual(qc["keywords"]["grid"], "fine")

    def test_parse_qcschema_output_energy_and_forces(self) -> None:
        payload = {
            "schema_name": "qcschema_output",
            "schema_version": 1,
            "driver": "gradient",
            "success": True,
            "return_result": [0.0, 0.0, 0.01, 0.0, 0.0, -0.01],
            "properties": {"return_energy": -1.125},
            "provenance": {"creator": "CalChem", "version": "0.7.0"},
        }
        parsed = ca.parse_qcschema_output(payload)
        self.assertAlmostEqual(parsed["energy"], -1.125 * ca.HARTREE_TO_EV, places=10)
        self.assertEqual(len(parsed["forces"]), 2)
        expected_fz = -0.01 * ca.HARTREE_PER_BOHR_TO_EV_PER_ANG
        self.assertAlmostEqual(parsed["forces"][0][2], expected_fz, places=10)
        self.assertAlmostEqual(parsed["forces"][1][2], -expected_fz, places=10)

    def test_parse_qcschema_output_error_raises(self) -> None:
        payload = {
            "schema_name": "qcschema_output",
            "success": False,
            "error": {"error_message": "SCF did not converge"},
        }
        with self.assertRaisesRegex(RuntimeError, "SCF did not converge"):
            ca.parse_qcschema_output(payload)

    def test_calculator_invokes_cli_via_mock_subprocess(self) -> None:
        atoms = {
            "symbols": ["H", "H"],
            "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        }
        fake_output = {
            "schema_name": "qcschema_output",
            "schema_version": 1,
            "driver": "gradient",
            "success": True,
            "return_result": [0.0, 0.0, 0.02, 0.0, 0.0, -0.02],
            "properties": {"return_energy": -1.16},
            "provenance": {"creator": "CalChem", "version": "0.7.0"},
        }

        def fake_run(cmd, **_kwargs):
            out_idx = cmd.index("--out") + 1
            Path(cmd[out_idx]).write_text(json.dumps(fake_output), encoding="utf-8")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(ca, "resolve_calchem_binary", return_value="calchem_cli"), \
                mock.patch("subprocess.run", side_effect=fake_run) as run_mock:
            calc = ca.CalChemCalculator(method="b3lyp", basis="sto-3g", threads=2, gpu=True)
            forces = calc.get_forces(atoms)
            self.assertIn("energy", calc.results)
            self.assertAlmostEqual(calc.results["energy"], -1.16 * ca.HARTREE_TO_EV, places=10)
            self.assertEqual(len(forces), 2)
            cmd_called = run_mock.call_args[0][0]
            self.assertIn("--qcschema", cmd_called)
            self.assertIn("--gpu", cmd_called)


if __name__ == "__main__":
    unittest.main()
