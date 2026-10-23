"""Persistence regression checks, without self-play or network training."""

import tempfile
import unittest
from pathlib import Path

import torch

from checkpoint_io import durable_torch_save, restart_load_path


class CheckpointPersistenceTests(unittest.TestCase):
    def test_full_state_roundtrip_and_corruption_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'best.pth.tar'
            first = {
                'iteration': 1, 'state_dict': {'weight': torch.arange(4)},
                'opt_state': {'momentum': torch.ones(4)},
                'sch_state': {'updates': 1000}, 'scaler_state': {},
                'rng_state': torch.get_rng_state(),
            }
            durable_torch_save(first, path, keep_previous=True)
            second = dict(first, iteration=2)
            durable_torch_save(second, path, keep_previous=True)
            self.assertEqual(torch.load(restart_load_path(path), weights_only=False)['iteration'], 2)
            path.write_bytes(bytes(128))
            restored = torch.load(restart_load_path(path), weights_only=False)
            self.assertEqual(restored['iteration'], 1)
            self.assertTrue(torch.equal(restored['rng_state'], first['rng_state']))
            self.assertTrue(torch.equal(restored['opt_state']['momentum'], first['opt_state']['momentum']))
            durable_torch_save(dict(first, iteration=2), path, keep_previous=True)
            self.assertEqual(torch.load(str(path) + '.previous', weights_only=False)['iteration'], 1)

    def test_save_does_not_consume_torch_randomness(self):
        with tempfile.TemporaryDirectory() as folder:
            before = torch.get_rng_state().clone()
            durable_torch_save({'state_dict': {}}, Path(folder) / 'checkpoint_0.pth.tar')
            self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_damaged_restart_without_backup_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'best.pth.tar'
            path.write_bytes(bytes(128))
            with self.assertRaisesRegex(RuntimeError, 'no full-state backup'):
                restart_load_path(path)


if __name__ == '__main__':
    unittest.main()
