"""Check the process-local memory/optimizer options without initializing CUDA."""
from types import SimpleNamespace
import unittest
from finetune_memory_bounded import configure_memory


class MemoryConfigurationTests(unittest.TestCase):
    def make(self, devices=1):
        calls = []
        cuda = SimpleNamespace(device_count=lambda: devices,
            get_device_properties=lambda device: SimpleNamespace(total_memory=96*2**30),
            set_per_process_memory_fraction=lambda value, device: calls.append((value, device)))
        class Trainer:
            def __init__(self):
                self.optimizer = SimpleNamespace(defaults={'lr': .0001, 'foreach': None},
                    param_groups=[{'lr': .0001, 'foreach': None}, {'weight_decay': .00001}])
            def create_optimizer(self):
                return self.optimizer
        return SimpleNamespace(cuda=cuda), Trainer, calls

    def test_bound_and_optimizer_preserve_identity_and_other_settings(self):
        torch, Trainer, calls = self.make()
        configure_memory(torch, Trainer, 22, True)
        trainer = Trainer(); optimizer = trainer.create_optimizer()
        self.assertIs(optimizer, trainer.optimizer)
        self.assertEqual(calls, [(22/96, 0)])
        self.assertEqual(optimizer.defaults, {'lr': .0001, 'foreach': False})
        self.assertEqual(optimizer.param_groups,
            [{'lr': .0001, 'foreach': False}, {'weight_decay': .00001, 'foreach': False}])
        self.assertIs(trainer.create_optimizer(), optimizer)

    def test_no_optimizer_override_when_disabled(self):
        torch, Trainer, _ = self.make(); before = Trainer.create_optimizer
        configure_memory(torch, Trainer, 22, False)
        self.assertIs(Trainer.create_optimizer, before)

    def test_invalid_bounds_and_multiple_visible_devices_rejected(self):
        for value in (-1, 0, float('nan'), float('inf'), 97):
            torch, Trainer, _ = self.make()
            with self.subTest(value=value), self.assertRaises(ValueError):
                configure_memory(torch, Trainer, value, True)
        torch, Trainer, _ = self.make(devices=2)
        with self.assertRaises(ValueError):
            configure_memory(torch, Trainer, 22, True)


if __name__ == '__main__':
    unittest.main()
