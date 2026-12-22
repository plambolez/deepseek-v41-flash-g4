"""Offline checks for the optional 1214 scratch edit."""
import argparse
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import abliterate
import cold


class EditTest(unittest.TestCase):
    @patch.dict("os.environ", PROJECT="test-project", BUCKET="test-bucket", READER_SA="reader@example.invalid",
                DS41_GENERATION_01="101", DS41_GENERATION_02="202")
    def test_launch_opt_in(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        args = argparse.Namespace(image="paired", startup_script=None, output=Path(tmp.name))
        with patch.object(abliterate, 'prepare', side_effect=Path.touch) as prepare:
            normal = ' '.join(cold.launch(args, 'vm', 'test'))
            prepare.assert_not_called()
            self.assertIn('ds41-autostart=1', normal)
            self.assertNotIn('ds41-edit', normal)
            args.abliterate = True
            edited = ' '.join(cold.launch(args, 'vm', 'test'))
            prepare.assert_called_once()
            self.assertIn('ds41-autostart=abliterate', edited)
            self.assertIn('ds41-edit=', edited)
            self.assertIn('ds41-recipe=', edited)
        with self.assertRaises(ValueError):
            abliterate.verified(b'corrupt')

    def test_all_finite_codes_and_exact_zeros(self):
        blocks = np.full((32, 4, 132), 127, 'B')
        blocks[:, :, 4:] = np.resize(np.r_[0:127, 128:255], (32, 4, 128))
        blocks[:, :, :4] = [125, 126, 127, 128]
        original = blocks.copy()
        q = np.eye(32, 2, dtype='f')
        abliterate.project(blocks[:, 1:3], q, 1, np.random.default_rng(42))
        # Unit directions in rows 0,1 remove exactly those rows in this stripe.
        original[:2, 1:3, 4:] = 0
        blocks[:2, 1:3, 4:] &= 127  # Either sign of zero is valid.
        np.testing.assert_array_equal(blocks, original)

    def test_scale_increase_is_local_and_repeated(self):
        blocks = np.full((64, 1, 132), 0, 'B')
        blocks[:, :, :4] = 127
        blocks[:2, 0, 4] = 126  # 448
        q = np.zeros((64, 2), 'f')
        q[:2, 0] = [0.6, -0.8]
        q[2, 1] = 1
        abliterate.project(blocks, q, 1, np.random.default_rng(11))
        np.testing.assert_array_equal(blocks[:32, 0, 0], 128)
        np.testing.assert_array_equal(blocks[32:, 0, 0], 127)
        np.testing.assert_array_equal(blocks[:, 0, 1:4], 127)
        # 448 * (1.12, .84), divided by the new scale 2 and rounded.
        self.assertIn(blocks[0, 0, 4], (119, 120))
        self.assertIn(blocks[1, 0, 4], (115, 116))
        blocks[0, 0, 0] = 255
        with self.assertRaises(ValueError):
            abliterate.project(blocks, q, 1, np.random.default_rng(11))
