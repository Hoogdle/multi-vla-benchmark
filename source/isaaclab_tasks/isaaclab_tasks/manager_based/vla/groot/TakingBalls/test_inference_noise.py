"""RNG contract tests without loading Torch or a model."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve_groot_official import InferenceNoiseController


class InferenceNoiseTests(unittest.TestCase):
    def make(self, mode="fresh"):
        rng = random.Random()
        calls = []
        def model(observation):
            calls.append(observation.copy())
            return observation["value"] + rng.random()
        return InferenceNoiseController(model, rng.seed, 123, mode), calls

    def test_default_advances_and_episode_reset_reproduces_sequence(self):
        controller, _ = self.make()
        expected = random.Random(123)
        values = [controller.get_action({"value": 0}) for _ in range(3)]
        self.assertEqual(values, [expected.random() for _ in range(3)])
        controller.set_policy_seed({"seed": 123})
        self.assertEqual(values, [controller.get_action({"value": 0}) for _ in range(3)])

    def test_fixed_noise_keeps_running_model_on_current_observation(self):
        controller, calls = self.make("fixed_per_episode")
        first = controller.get_action({"value": 0})
        self.assertEqual(first, controller.get_action({"value": 0}))
        self.assertEqual(controller.get_action({"value": 7}), 7 + first)
        self.assertEqual(calls, [{"value": 0}, {"value": 0}, {"value": 7}])

    def test_new_episode_changes_noise_and_reset_restores_it(self):
        controller, _ = self.make("fixed_per_episode")
        first = controller.get_action({"value": 0})
        self.assertEqual(controller.set_policy_seed({"seed": 456}), {"status": "ok", "seed": 456})
        second = controller.get_action({"value": 0})
        self.assertNotEqual(first, second)
        self.assertEqual(second, controller.get_action({"value": 0}))
        controller.set_policy_seed({"seed": 123})
        self.assertEqual(first, controller.get_action({"value": 0}))

    def test_request_seed_isolated_by_episode_and_call_index(self):
        controller, calls = self.make()
        first = controller.get_action({"value": 0, "__policy_seed__": 11, "__policy_call_index__": 4})
        other = controller.get_action({"value": 0, "__policy_seed__": 12, "__policy_call_index__": 4})
        repeated = controller.get_action({"value": 0, "__policy_seed__": 11, "__policy_call_index__": 4})
        next_call = controller.get_action({"value": 0, "__policy_seed__": 11, "__policy_call_index__": 5})
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, other)
        self.assertNotEqual(first, next_call)
        self.assertEqual(calls, [{"value": 0}] * 4)

    def test_request_seed_pair_required(self):
        controller, _ = self.make()
        with self.assertRaises(ValueError):
            controller.get_action({"value": 0, "__policy_seed__": 11})

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.make("unknown")


if __name__ == "__main__":
    unittest.main()
