# Copyright 2026 REFFT authors.
"""Unit tests for LFM cross-program residual contract."""

from __future__ import annotations

import unittest

from lfm2_5_8b_a1b.cross_program_contract import (
    CrossProgramResidContract,
    CrossProgramResidRole,
)


class CrossProgramResidRoleTest(unittest.TestCase):
    """Role mapping and load/store obligations."""

    def test_layer_child_roles_with_lm(self) -> None:
        n = 6
        self.assertEqual(
            CrossProgramResidRole.for_layer_child(
                0, n_layer_parts=n, with_lm_head=True
            ),
            CrossProgramResidRole.FIRST,
        )
        self.assertEqual(
            CrossProgramResidRole.for_layer_child(
                3, n_layer_parts=n, with_lm_head=True
            ),
            CrossProgramResidRole.MIDDLE,
        )
        self.assertEqual(
            CrossProgramResidRole.for_layer_child(
                5, n_layer_parts=n, with_lm_head=True
            ),
            CrossProgramResidRole.MIDDLE,
        )

    def test_layer_child_last_body_without_lm(self) -> None:
        self.assertEqual(
            CrossProgramResidRole.for_layer_child(
                2, n_layer_parts=3, with_lm_head=False
            ),
            CrossProgramResidRole.LAST_BODY,
        )

    def test_every_role_loads_resid(self) -> None:
        for role in CrossProgramResidRole:
            self.assertTrue(
                role.must_load_resid_from_io(),
                msg=f"{role} must load residual (VTCM cold per Launch)",
            )

    def test_store_obligations(self) -> None:
        self.assertTrue(CrossProgramResidRole.FIRST.must_store_resid_to_io())
        self.assertTrue(CrossProgramResidRole.MIDDLE.must_store_resid_to_io())
        self.assertTrue(CrossProgramResidRole.LAST_BODY.must_store_resid_to_io())
        self.assertFalse(CrossProgramResidRole.LM_HEAD.must_store_resid_to_io())
        self.assertFalse(
            CrossProgramResidRole.LM_ONLY_EXTERNAL.must_store_resid_to_io()
        )

    def test_lm_head_runs_lm(self) -> None:
        self.assertTrue(CrossProgramResidRole.LM_HEAD.run_lm_head())
        self.assertTrue(CrossProgramResidRole.LM_ONLY_EXTERNAL.run_lm_head())
        self.assertFalse(CrossProgramResidRole.FIRST.run_lm_head())


class CrossProgramResidContractTest(unittest.TestCase):
    """Slot geometry from layout-like object."""

    def test_from_layout_like(self) -> None:
        class _Cfg:
            hidden = 2048

        class _Lay:
            cfg = _Cfg()
            dc_hidden = 16
            dc_hidden_out = 100

        c = CrossProgramResidContract.from_layout(_Lay())  # type: ignore[arg-type]
        self.assertEqual(c.slot_off, 16)
        self.assertEqual(c.slot_bytes, 4096)
        self.assertEqual(c.token_out_off, 100)
        c.validate_role(CrossProgramResidRole.FIRST)


if __name__ == "__main__":
    unittest.main()
