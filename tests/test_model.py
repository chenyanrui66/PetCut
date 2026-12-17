import unittest

import numpy as np
import torch

from petcut.model import PetModel
from petcut.training.train import candidate_loss, loss_per_instance


class ModelTest(unittest.TestCase):
    def test_joint_points_and_history(self):
        m = PetModel("cpu")
        f = m.encode(np.zeros((90, 160, 3), dtype=np.uint8))
        points = [[50, 30], [115, 40]]
        for multi in (False, True):
            m.multimask = multi
            z, scores, low = m.initial_predictions(f, points)
            n = 3 if multi else 1
            self.assertEqual(z.shape, (2, n, 90, 160))
            self.assertEqual(scores.shape, (2, n))
            prior = low[0:1, -1:].clone()
            result, scores, logits = m.decode_interactive(f, points, [1, 0], prior)
            self.assertEqual(result.shape, (n, 90, 160))
            self.assertEqual(logits.shape, (1, n, 256, 256))
            self.assertFalse(logits.requires_grad)
            fresh = m.decode_interactive(f, points, [1, 0])[2]
            self.assertFalse(torch.equal(fresh, logits))

    def test_candidate_loss(self):
        labels = torch.tensor([[[1, 0, 255]], [[0, 1, 255]]])
        z = torch.tensor([[[[3., -3., 8.]], [[-2., 2., 8.]], [[2., 2., 8.]]]]
                         * 2, requires_grad=True)
        scores = torch.tensor([[.2, .3, .8], [.1, .9, .2]], requires_grad=True)
        loss, selected = candidate_loss(z, scores, labels)
        torch.testing.assert_close(selected, torch.tensor([.5, 1.]))
        loss.sum().backward()
        self.assertEqual(z.grad.abs().sum((-1, -2)).bool().tolist(),
                         [[True, False, False], [False, True, False]])
        self.assertFalse(z.grad[..., 2].any())
        self.assertTrue(scores.grad.ne(0).all())

    def test_validity(self):
        z = torch.tensor([[[0.0, 0.0, 0.0]]], requires_grad=True)
        loss_per_instance(z, torch.tensor([[[1, 0, 255]]])).sum().backward()
        self.assertTrue(
            z.grad[0, 0, 0] < 0 and z.grad[0, 0, 1] > 0 and z.grad[0, 0, 2] == 0
        )

    def test_multiple_queries(self):
        m = PetModel("cpu")
        m.trainable()
        rgb = np.zeros((90, 160, 3), dtype="uint8")
        rgb[15:50, 30:80, 1] = 255
        f = m.encode(rgb)
        self.assertEqual(tuple(f[0].shape), (1, 256, 64, 64))
        qs = [[50, 30], [115, 40]]
        with torch.no_grad():
            masks, scores = m.decode_candidates(f, qs)
            self.assertEqual(tuple(masks.shape), (2, 3, 90, 160))
            outputs = m.decode(f, qs)
            torch.testing.assert_close(outputs, masks[torch.arange(2), scores.argmax(1)])
            for i, q in enumerate(qs):
                torch.testing.assert_close(
                    outputs[i], m.decode(f, [q])[0], rtol=1e-4, atol=1e-4
                )
        z, scores = m.decode_candidates(f, qs)
        candidate_loss(z, scores, torch.zeros_like(z[:, 0]))[0].mean().backward()
        dec = m.net.mask_decoder
        self.assertTrue(any(p.grad is not None for p in dec.iou_prediction_head.parameters()))
        self.assertFalse(any(p.requires_grad for p in dec.output_hypernetworks_mlps[0].parameters()))
        self.assertTrue(
            any(p.grad is not None for p in m.net.mask_decoder.parameters())
        )
        for enc in [m.net.image_encoder, m.net.prompt_encoder]:
            self.assertTrue(all(p.grad is None for p in enc.parameters()))
