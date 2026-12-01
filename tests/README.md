Run the loss regression checks from the repository root with the training
dependencies installed:

```bash
python -m unittest discover -s tests -v
```

The checks use CPU tensors and synthetic 16 kHz audio, without datasets or
checkpoints. They cover channel averaging, padding masks, empty masks, and finite
reconstruction gradients for identical audio, silence, and differing audio.
Identical audio and silence are checked with gradient checkpointing both enabled
and disabled.

Content normalization checks use smaller convolution widths with the real audio
pipeline. They verify that regular and streaming-wrapper forwards normalize large
content features, that saved generator weights preserve inference results, and
that decoder training loads and freezes the pretrained encoder's learned
normalization. They do not exercise the incomplete streaming buffer implementation.

Stage 2 regression checks additionally cover padding-invariant pitch, speaker
pooling and model outputs, finite empty and single-frame masks, unbatched and
multiple batch dimensions, crop-aligned loss masks, shuffled training data, and
zero feature-matching loss for identical audio after a discriminator update.
The trainer checks use small learnable models with the real loss implementations.

Validation on 2026-11-06 used the existing
`checkpoints/svc_111_content_encoder/model.safetensors`, one RTX 4090 (24 GiB),
float32 without mixed precision, batch size 16, and the three configured training
splits. A temporary wrapper checked every update for finite losses, activations and
gradients, verified frozen encoder/normalization parameters, and verified the
logged total against the weighted losses:

```bash
.venv/bin/accelerate launch --num_processes 1 --num_machines 1 --mixed_precision no \
    /tmp/streamvc_decoder_smoke.py decoder \
    --run-name svc_112_loss_check_20261106 --batch-size 16 --num-epochs 1 --lr 1e-5 \
    --datasets.train-dataset-path ./dataset/train.clean.360 ./dataset/train.clean.100 ./dataset/train.other.500 \
    --limit-num-batches 50 --print-interval 1 \
    --model-checkpoint-path /tmp/streamvc-loss-check-20261106 \
    --model-checkpoint-interval 500 --log-gradient-interval 1 \
    --content-encoder-checkpoint ./checkpoints/svc_111_content_encoder/model.safetensors \
    lr-scheduler:cosine-annealing-warm-restarts --lr-scheduler.T-0 3000
```

All 50 steps and 100 gradient checks passed. Generator total changed from 203.47
to 113.30; reconstruction changed from 197.75 to 109.62. Generated waveform peaks
ranged from 0.0665 to 0.1837. Normalized content RMS ranged from 1.30 to 1.56 while
the raw encoder features remained around 1e18. The small run checks stability,
not convergence or speech quality across all configured splits. Its metrics and
checkpoints are under `/tmp/streamvc-loss-check-20261106`; normal training can use
`train.py` in place of the temporary wrapper.

The inference CLI loaded the resulting generator checkpoint on CPU:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B inference.py \
    -c /tmp/streamvc-loss-check-20261106/svc_112_loss_check_20261106_generator/model.safetensors \
    -s dataset/train.clean.360/shard_0/1509_143477_000006_000000.ogg \
    -t dataset/train.clean.100/shard_0/1970_28415_000032_000000.ogg \
    -o /tmp/streamvc-loss-check-20261106/converted.wav
```

Output was finite mono audio at 16 kHz: 55,040 samples (3.44 seconds), peak 0.131,
RMS 0.0185. The saved checkpoint contains both `content_norm.weight` and
`content_norm.bias`.

Validation on 2026-11-20 passed all 18 CPU regression checks. The new tests first
reproduced ten failures before the fixes. A real stage 2 smoke run used one RTX
4090, float32, batch size 2, the three existing training splits, the existing
content encoder checkpoint, and full padded clips capped at 10 seconds:

```bash
.venv/bin/accelerate launch --num_processes 1 --num_machines 1 --mixed_precision no \
    /tmp/streamvc_decoder_smoke.py decoder \
    --run-name svc_112_stage2_fixes_20261120 --batch-size 2 --num-epochs 1 --lr 1e-5 \
    --datasets.train-dataset-path ./dataset/train.clean.360 ./dataset/train.clean.100 ./dataset/train.other.500 \
    --limit-num-batches 20 --print-interval 1 \
    --model-checkpoint-path /tmp/streamvc-stage2-fixes-20261120 \
    --model-checkpoint-interval 500 --log-gradient-interval 1 \
    --content-encoder-checkpoint ./checkpoints/svc_111_content_encoder/model.safetensors \
    lr-scheduler:cosine-annealing-warm-restarts --lr-scheduler.T-0 3000
```

All 20 updates and 40 gradient checks passed with finite losses and activations;
encoder and normalization parameters remained frozen. State and model saving
completed. This validates the training path, not long-run convergence or speech
quality. Results are under `/tmp/streamvc-stage2-fixes-20261120`.

CPU inference loaded the new generator with the existing two-input API:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -B inference.py \
    -c /tmp/streamvc-stage2-fixes-20261120/svc_112_stage2_fixes_20261120_generator/model.safetensors \
    -s dataset/train.clean.360/shard_0/1509_143477_000006_000000.ogg \
    -t dataset/train.clean.100/shard_0/1970_28415_000032_000000.ogg \
    -o /tmp/streamvc-stage2-fixes-20261120/converted.wav
```

Output was finite mono audio at 16 kHz, 55,040 samples, peak 0.0605 and RMS 0.0356.
The new generator preserves the tensor keys and shapes of the existing
`checkpoints/svc_112_state/model.safetensors` checkpoint.
