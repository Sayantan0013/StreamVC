import unittest

import torch

from streamvc.train.loss import ReconstructionLoss, masked_mean_from_ratios


class MaskedMeanTests(unittest.TestCase):
    def test_mean_and_gradients_exclude_padding_and_average_channels(self):
        values = torch.tensor(
            [[[1.0, 3.0, 99.0, 99.0], [5.0, 7.0, 99.0, 99.0]],
             [[9.0, 99.0, 99.0, 99.0], [11.0, 99.0, 99.0, 99.0]]],
            requires_grad=True,
        )
        loss = masked_mean_from_ratios(values, torch.tensor([0.5, 0.25]))
        torch.testing.assert_close(loss, torch.tensor(6.0))
        loss.backward()
        expected_gradient = torch.zeros_like(values)
        expected_gradient[0, :, :2] = 1.0 / 6
        expected_gradient[1, :, :1] = 1.0 / 6
        torch.testing.assert_close(values.grad, expected_gradient)

    def test_empty_mask_has_zero_loss_and_gradients(self):
        values = torch.ones(2, 64, 4, requires_grad=True)
        loss = masked_mean_from_ratios(values, torch.zeros(2))
        torch.testing.assert_close(loss, torch.tensor(0.0))
        loss.backward()
        torch.testing.assert_close(values.grad, torch.zeros_like(values))


class ReconstructionLossTests(unittest.TestCase):
    def test_identical_audio_and_silence_have_finite_gradients(self):
        generator = torch.Generator().manual_seed(0)
        # Synthetic audio at 16 kHz; enough samples for the largest STFT window.
        audio = torch.randn(1, 4096, generator=generator) * 0.05
        for checkpointing in (False, True):
            for original in (audio, torch.zeros_like(audio)):
                with self.subTest(
                    checkpointing=checkpointing,
                    silent=bool(original.count_nonzero() == 0),
                ):
                    generated = original.clone().requires_grad_()
                    loss = ReconstructionLoss(
                        gradient_checkpointing=checkpointing
                    )(original, generated, torch.ones(1))
                    self.assertTrue(torch.isfinite(loss).item())
                    loss.backward()
                    self.assertTrue(torch.isfinite(generated.grad).all().item())
                    torch.testing.assert_close(
                        generated.grad, torch.zeros_like(generated)
                    )

    def test_different_audio_has_finite_nonzero_gradients(self):
        generator = torch.Generator().manual_seed(1)
        original = torch.randn(1, 4096, generator=generator) * 0.05
        generated = (original * 0.8).requires_grad_()
        loss = ReconstructionLoss()(original, generated, torch.ones(1))
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(generated.grad).all().item())
        self.assertGreater(generated.grad.abs().max().item(), 0)


if __name__ == "__main__":
    unittest.main()
