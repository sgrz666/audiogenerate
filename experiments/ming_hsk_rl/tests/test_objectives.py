import unittest

import torch

from exam_rl.objectives import advantages, coefficients, velocity_loss, RewardWeights


class ObjectivesTest(unittest.TestCase):
    def test_equal_components_and_severe_gate(self):
        clean = dict(content=0.9, sim=0.5, speed=0.5, pause=0.5, naturalness=0.5, severe=False)
        severe = dict(content=1, sim=1, speed=1, pause=1, naturalness=1, severe=True)
        self.assertEqual(advantages([clean, clean], RewardWeights())[0], [0, 0])
        scores, _ = advantages([clean, severe], RewardWeights())
        self.assertGreater(scores[0], scores[1])
        self.assertAlmostEqual(sum(scores), 0)

    def test_loca_labels_keep_group_credit_and_exclude_unknown(self):
        labels = torch.tensor([1, 0, -1, 1])
        result = coefficients(0.1, labels, 0.3)
        torch.testing.assert_close(result, torch.tensor([0.2, -0.1, 0.1, 0.2]))

    def test_loca_positive_and_negative_gradients_saturate(self):
        current = torch.tensor([[[0.25]], [[2.0]], [[0.98]], [[0.98]]], requires_grad=True)
        reference = torch.ones_like(current)
        target = torch.zeros_like(current)
        credit = torch.tensor([1.0, -1.0, 1.0, -1.0])
        loss, _ = velocity_loss("loca", current, target, reference, credit, 0.0)
        loss.backward()
        self.assertEqual(current.grad[:2].abs().sum().item(), 0)
        self.assertGreater(current.grad[2].item(), 0)
        self.assertLess(current.grad[3].item(), 0)

    def test_diffusion_nft_reward_selects_opposite_directions(self):
        old = torch.zeros(2, 1, 1)
        model = old.clone().requires_grad_()
        loss, _ = velocity_loss("nft", model, torch.ones_like(model), old, torch.tensor([1., -1.]),
                                0.0, old=old, time=torch.full((2,), 0.5))
        self.assertGreaterEqual(loss.item(), 0.0)
        loss.backward()
        self.assertLess(model.grad[0].item(), 0)
        self.assertGreater(model.grad[1].item(), 0)


if __name__ == "__main__":
    unittest.main()
