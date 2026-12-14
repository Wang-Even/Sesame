"""Check periodic control at episode resets and at the actuator clamp."""
import unittest

import torch

from sesame_rl.periodic_policy import PeriodicActionMap, PeriodicTrainingEnv


class Observation(dict):
    def set(self, key, value):
        self[key] = value
        return self


class TwoEnvs:
    def __init__(self):
        self.episode_length_buf = torch.tensor([14, 7])

    def step(self, actions):
        self.applied = actions.clamp(-1.0, 1.0)
        self.episode_length_buf = torch.tensor([15, 0])
        observation = Observation(policy=torch.zeros(2, 36))
        observation["policy"][:, -8:] = self.applied
        observation["policy"][1] = 0
        return observation, torch.zeros(2), torch.tensor([False, True]), {}


class PeriodicControlTest(unittest.TestCase):
    def setUp(self):
        table = torch.tensor([-0.5, 0.5]).unsqueeze(1).expand(2, 8)
        self.mapper = PeriodicActionMap(table, period_s=0.28, ramp_s=0.04, dt=0.02, arm="D")

    def test_ramp_interpolation_and_wrap(self):
        steps = torch.tensor([0, 1, 7, 14, 21, 28])
        expected = torch.tensor([0.0, (-0.5 + 1.0 / 7.0) * 0.5, 0.5, -0.5, 0.5, -0.5])
        torch.testing.assert_close(self.mapper.reference(steps)[:, 0], expected)

    def test_composition_and_episode_reset(self):
        simulator = TwoEnvs()
        env = PeriodicTrainingEnv(simulator, self.mapper)
        raw = torch.tensor([1.2, -1.2]).unsqueeze(1).expand(2, 8)
        obs, _, done, _ = env.step(raw)
        expected = torch.tensor([0.7, -0.7]).unsqueeze(1).expand(2, 8)
        torch.testing.assert_close(simulator.applied, expected)
        torch.testing.assert_close(obs["policy"][0, 28:36], expected[0])
        self.assertTrue(done[1].item())
        torch.testing.assert_close(obs["policy"][1, 36:], torch.tensor([0., 1.]))


if __name__ == "__main__":
    unittest.main()
