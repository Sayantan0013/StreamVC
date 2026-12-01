import unittest

import torch
import torch.nn.functional as F

from streamvc.f0 import F0Estimator
from streamvc.modules import LearnablePooling
from test_content_normalization import small_model


def voiced_audio(samples: int = 6400) -> torch.Tensor:
    time = torch.arange(samples) / 16000
    return (0.1 * torch.sin(2 * torch.pi * (180 * time + 140 * time.square())))[None]


class PaddingConditioningTests(unittest.TestCase):
    def test_pitch_valid_frames_do_not_change_with_right_padding(self):
        estimator = F0Estimator()
        audio = voiced_audio()
        padded = F.pad(audio, (0, 6400))
        mask = torch.arange(12800)[None] < 6400
        expected = estimator(audio)
        try:
            actual = estimator(padded, mask=mask)
        except TypeError as error:
            self.fail(f"Pitch estimation must accept a padding mask: {error}")
        torch.testing.assert_close(actual[:, :20], expected)
        torch.testing.assert_close(actual[:, 20:], torch.zeros(1, 20, 9))

    def test_pitch_empty_and_single_frame_masks_are_finite(self):
        estimator = F0Estimator()
        audio = voiced_audio(3200).expand(2, -1).clone()
        mask = torch.zeros_like(audio, dtype=torch.bool)
        mask[1, :320] = True
        try:
            actual = estimator(audio, mask=mask)
        except TypeError as error:
            self.fail(f"Pitch estimation must accept a padding mask: {error}")
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual[0], torch.zeros(10, 9))
        torch.testing.assert_close(actual[1, 1:], torch.zeros(9, 9))

    def test_pooling_excludes_padding_from_weights_and_gradients(self):
        torch.manual_seed(0)
        pooling = LearnablePooling(64)
        valid = torch.randn(1, 4, 64)
        padded = torch.cat([valid, torch.full_like(valid, 10000)], dim=1)
        padded.requires_grad_()
        mask = torch.tensor([[True] * 4 + [False] * 4])
        expected = pooling(valid)
        try:
            actual = pooling(padded, mask=mask)
        except TypeError as error:
            self.fail(f"Speaker pooling must accept a padding mask: {error}")
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        torch.testing.assert_close(padded.grad[:, 4:], torch.zeros(1, 4, 64))
        self.assertTrue(torch.isfinite(padded.grad).all().item())

    def test_empty_pooling_mask_returns_finite_zero_embedding(self):
        pooling = LearnablePooling(64)
        features = torch.randn(2, 4, 64, requires_grad=True)
        try:
            actual = pooling(features, mask=torch.zeros(2, 4, dtype=torch.bool))
        except TypeError as error:
            self.fail(f"Speaker pooling must accept a padding mask: {error}")
        torch.testing.assert_close(actual, torch.zeros(2, 64))
        actual.sum().backward()
        torch.testing.assert_close(features.grad, torch.zeros_like(features))

    def test_masked_model_matches_unpadded_audio(self):
        model = small_model()
        audio = voiced_audio()
        padded = F.pad(audio, (0, 6400))
        mask = torch.arange(12800)[None] < 6400
        with torch.no_grad():
            expected = model(audio, audio)
            try:
                actual = model(padded, padded, source_mask=mask, target_mask=mask)
            except TypeError as error:
                self.fail(f"The model must accept source and target padding masks: {error}")
        torch.testing.assert_close(actual[:, :6400], expected)

    def test_masks_support_unbatched_and_multiple_batch_dimensions(self):
        model = small_model()
        audio = voiced_audio(3200)
        mask = torch.ones_like(audio, dtype=torch.bool)
        with torch.no_grad():
            expected = model(audio, audio)[0]
            try:
                unbatched = model(audio[0], audio[0], source_mask=mask[0], target_mask=mask[0])
                batched = model(audio.expand(2, 3, -1), audio.expand(2, 3, -1),
                                source_mask=mask.expand(2, 3, -1),
                                target_mask=mask.expand(2, 3, -1))
            except TypeError as error:
                self.fail(f"The model must accept source and target padding masks: {error}")
        torch.testing.assert_close(unbatched, expected)
        torch.testing.assert_close(batched, expected.expand(2, 3, -1))


if __name__ == "__main__":
    unittest.main()
