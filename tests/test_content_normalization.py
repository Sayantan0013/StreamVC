from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch

from config.training_config import DatasetsConfig, DecoderTrainingConfig
from streamvc.encoder_decoder import Decoder, Encoder
from streamvc.model import StreamVC, _StreamingStreamVC
from streamvc.train.encoder_classifier import EncoderClassifier
import train


def small_model() -> StreamVC:
    # Keep the real audio pipeline and 64-dimensional content features, with
    # smaller convolution widths so checkpoint tests run quickly on CPU.
    with patch("streamvc.model.Encoder", side_effect=lambda **kwargs: Encoder(
        scale=1, embedding_dim=kwargs["embedding_dim"]
    )), patch("streamvc.model.Decoder", side_effect=lambda **kwargs: Decoder(
        scale=1, embedding_dim=kwargs["embedding_dim"],
        conditioning_dim=kwargs["conditioning_dim"]
    )):
        return StreamVC().eval()


class ContentNormalizationTests(unittest.TestCase):
    def test_normal_and_streaming_features_use_learned_normalization(self):
        model = small_model()
        audio = torch.randn(1, 3200) * 0.05
        with torch.no_grad():
            model.content_norm.weight.fill_(1.5)
            model.content_norm.bias.fill_(0.25)
        # Emulate the pretrained encoder's very large but finite features.
        model.content_encoder.register_forward_hook(
            lambda module, inputs, output: output * 1e12
        )
        features = []
        model.decoder.register_forward_pre_hook(
            lambda module, inputs: features.append(inputs[0].detach().clone())
        )
        with torch.no_grad():
            raw_content = model.content_encoder(audio)
            expected = model.content_norm(raw_content)
            normal_audio = model(audio, audio)
            target = model.speech_pooling(model.speech_encoder(audio))
            streaming_audio = _StreamingStreamVC(model, target).forward(audio)
        self.assertEqual(len(features), 2)
        for actual in features:
            torch.testing.assert_close(actual[..., :64], expected)
            self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(normal_audio, streaming_audio)
        self.assertTrue(torch.isfinite(normal_audio).all().item())
        self.assertLess(normal_audio.abs().max().item(), 10)

    def test_generator_checkpoint_preserves_normalized_inference(self):
        model = small_model()
        audio = torch.randn(1, 3200) * 0.05
        with torch.no_grad():
            model.content_norm.weight.fill_(2)
            model.content_norm.bias.fill_(0.3)
            expected = model(audio, audio)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "model.safetensors")
            save_file(model.state_dict(), checkpoint)
            restored = small_model()
            restored.load_state_dict(load_file(checkpoint))
            with torch.no_grad():
                actual = restored(audio, audio)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(restored.content_norm.weight, model.content_norm.weight)
        torch.testing.assert_close(restored.content_norm.bias, model.content_norm.bias)

    def test_training_saves_generator_in_inference_checkpoint_format(self):
        model = small_model()
        trainer = object.__new__(train.DecoderTrainer)
        trainer.models = {"generator": model}
        with tempfile.TemporaryDirectory() as directory:
            trainer.config = DecoderTrainingConfig(
                run_name="checkpoint_test", datasets=DatasetsConfig(),
                content_encoder_checkpoint="unused", model_checkpoint_path=directory,
            )
            trainer.save_models()
            checkpoint = Path(directory) / "checkpoint_test_generator" / "model.safetensors"
            self.assertTrue(checkpoint.is_file())
            restored = small_model()
            restored.load_state_dict(load_file(str(checkpoint)))
            torch.testing.assert_close(restored.content_norm.weight, model.content_norm.weight)
            torch.testing.assert_close(restored.content_norm.bias, model.content_norm.bias)

    def test_decoder_transfers_and_freezes_encoder_and_normalization(self):
        model = small_model()
        classifier = EncoderClassifier(model.content_encoder, 64, 100)
        with torch.no_grad():
            classifier.norm.weight.fill_(1.7)
            classifier.norm.bias.fill_(0.4)

        def initialize_base(trainer, config):
            trainer.config = config
            trainer.models = {}
            trainer._prepered_training = False
            trainer.total_steps = 1
            trainer.train_dataloader = []

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "encoder.safetensors")
            save_file(classifier.state_dict(), checkpoint)
            config = DecoderTrainingConfig(
                run_name="normalization_test", datasets=DatasetsConfig(),
                content_encoder_checkpoint=checkpoint,
            )
            with patch.object(train.TrainerBase, "__init__", initialize_base), \
                    patch.object(train, "StreamVC", return_value=small_model()), \
                    patch.object(train, "Discriminator", return_value=torch.nn.Linear(1, 1)), \
                    patch.object(train.accelerator, "prepare", side_effect=lambda *items: items):
                trainer = train.DecoderTrainer(config)
                trainer.prepare_training()
        torch.testing.assert_close(trainer.generator.content_norm.weight, classifier.norm.weight)
        torch.testing.assert_close(trainer.generator.content_norm.bias, classifier.norm.bias)
        for module in (trainer.generator.content_encoder, trainer.generator.content_norm):
            self.assertFalse(any(parameter.requires_grad for parameter in module.parameters()))
        optimized = {id(parameter) for group in trainer.optimizer_generator.param_groups
                     for parameter in group["params"]}
        self.assertTrue(all(id(parameter) not in optimized
                            for parameter in trainer.generator.content_norm.parameters()))


if __name__ == "__main__":
    unittest.main()
