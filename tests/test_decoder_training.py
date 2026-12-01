from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import RandomSampler, SequentialSampler

from config.training_config import DatasetsConfig, DecoderTrainingConfig
from streamvc.train.loss import (
    DiscriminatorLoss, FeatureLoss, GeneratorLoss, ReconstructionLoss,
)
import train


class DelayedGenerator(torch.nn.Module):
    """A learnable gain with the trainer's two-frame output delay."""
    def __init__(self, gain: float):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(gain))
        self.masks = None

    def forward(self, source, target, *, source_mask=None, target_mask=None):
        self.masks = (source_mask, target_mask)
        return F.pad(source * self.gain, (640, 0))[..., :source.shape[-1]]


class LinearDiscriminator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, audio):
        features = audio[:, None] * self.weight
        return [[features, features.mean(dim=-1, keepdim=True)] for _ in range(3)]


def decoder_trainer(gain: float = 1.0) -> train.DecoderTrainer:
    trainer = object.__new__(train.DecoderTrainer)
    trainer.config = DecoderTrainingConfig(run_name="test", datasets=DatasetsConfig())
    trainer.global_step = train.CounterState()
    trainer.generator = DelayedGenerator(gain)
    trainer.discriminator = LinearDiscriminator()
    trainer.optimizer_generator = torch.optim.SGD(trainer.generator.parameters(), lr=1e-3)
    trainer.optimizer_discriminator = torch.optim.SGD(trainer.discriminator.parameters(), lr=0.1)
    trainer.scheduler_generator = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        trainer.optimizer_generator, T_0=10,
    )
    trainer.scheduler_discriminator = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        trainer.optimizer_discriminator, T_0=10,
    )
    trainer.generator_loss_fn = GeneratorLoss()
    trainer.discriminator_loss_fn = DiscriminatorLoss()
    trainer.feature_loss_fn = FeatureLoss()
    trainer.reconstruction_loss_fn = ReconstructionLoss()
    return trainer


class DecoderTrainingTests(unittest.TestCase):
    def test_identical_audio_has_zero_feature_loss_after_discriminator_update(self):
        trainer = decoder_trainer()
        audio = torch.ones(1, 3200)
        logged = {}
        with patch.object(train.accelerator, "log", side_effect=lambda values, **kw: logged.update(values)):
            trainer.train_step(audio, None, torch.ones_like(audio, dtype=torch.bool))
        self.assertLess(trainer.discriminator.weight.item(), 2.0)
        self.assertEqual(logged["loss/feature_matching"], 0.0)

    def test_reconstruction_mask_matches_cropped_target(self):
        trainer = decoder_trainer(gain=0.8)
        audio = torch.stack([torch.linspace(0.1, 0.3, 3200), torch.full((3200,), 0.2)])
        mask = torch.ones_like(audio, dtype=torch.bool)
        mask[0, 1600:] = False
        audio = audio.masked_fill(~mask, 0)
        # After the 640-sample crop, valid lengths are 1600 and 2560.
        target = audio[:, :2560]
        expected = ReconstructionLoss()(target, target * 0.8, torch.tensor([0.625, 1.0]))
        logged = {}
        with patch.object(train.accelerator, "log", side_effect=lambda values, **kw: logged.update(values)):
            trainer.train_step(audio, None, mask)
        self.assertAlmostEqual(logged["loss/reconstruction"], expected.item(), places=5)

    def test_training_passes_masks_to_both_conditioning_branches(self):
        trainer = decoder_trainer()
        audio = torch.ones(1, 3200)
        mask = torch.ones_like(audio, dtype=torch.bool)
        with patch.object(train.accelerator, "log"):
            trainer.train_step(audio, None, mask)
        self.assertIs(trainer.generator.masks[0], mask)
        self.assertIs(trainer.generator.masks[1], mask)

    def test_training_shuffles_and_development_keeps_sequential_order(self):
        with tempfile.TemporaryDirectory() as directory:
            shard = Path(directory) / "shard_0"
            shard.mkdir()
            for i in range(4):
                sf.write(shard / f"{i}.ogg", np.zeros(3200), 16000)
                np.save(shard / f"{i}.npy", np.zeros(10, dtype=np.int64))
            config = DecoderTrainingConfig(
                run_name="test", batch_size=2,
                datasets=DatasetsConfig(train_dataset_path=directory, dev_dataset_path=directory),
            )
            trainer = object.__new__(train.DecoderTrainer)
            train.TrainerBase.__init__(trainer, config)
            self.assertIsInstance(trainer.train_dataloader.sampler, RandomSampler)
            self.assertIsInstance(trainer.dev_dataloader.sampler, SequentialSampler)


if __name__ == "__main__":
    unittest.main()
