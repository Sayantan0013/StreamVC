# Repository Guidelines

## Project Structure & Module Organization

StreamVC is an unofficial PyTorch implementation of voice conversion. `streamvc/` contains the model, encoders, decoder, pooling, pitch, and energy estimation. `streamvc/train/` holds dataset loading, classifiers, discriminators, and losses. `config/` defines training dataclasses and learning-rate schedulers. Root scripts handle preprocessing (`preprocess_dataset.py`), training (`train.py`), and inference (`inference.py`). Generated audio and labels belong in `dataset/`, model weights in `checkpoints/`, and TensorBoard output in `logs/`; these directories are ignored by Git. No tracked test or asset directory exists.

## Build, Test, and Development Commands

Run commands from the repository root in a virtual environment. There is no separate build step.

- `pip install -r requirements-training.txt`: install training and preprocessing dependencies.
- `pip install -r requirements-inference.txt`: install the smaller inference dependency set.
- `python preprocess_dataset.py --split train.clean.100`: download LibriTTS and generate sharded `.ogg` audio and `.npy` HuBERT labels.
- `accelerate config`: configure the training environment.
- `accelerate launch train.py content-encoder --help`: inspect content-encoder training options; use `decoder --help` for the second stage. Decoder training requires a content-encoder checkpoint.
- `python inference.py -c model.safetensors -s source.wav -t target.wav -o out.wav`: convert source speech using the target speaker reference.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for functions, variables, and modules, `PascalCase` for classes, and uppercase constants. Follow nearby formatting; no formatter or linter is configured. Add type hints to new interfaces and use dataclasses for training configuration. Make tensor shapes, sample rates, and device handling explicit when changing audio operations.

## Testing Guidelines

No automated test framework or coverage threshold is configured. Validate affected CLI help commands and run a small preprocessing, training, or inference smoke check as appropriate. For model changes, check tensor dimensions, finite losses, and output audio at 16 kHz. Record the device, dataset split, checkpoint, command, and result. If adding automated tests, place them in `tests/` with `test_*.py` names and document the runner.

## Commit & Pull Request Guidelines

Recent commits use short, descriptive subjects such as `fix README` and `fixed feature loss`; no strict prefix convention is established. Keep commits focused. PRs should explain the change, link relevant issues, and include validation commands and results. Include audio examples or training metrics when behavior changes. Do not commit datasets, checkpoints, or logs. Streaming inference remains incomplete; describe any changes to that path precisely.
