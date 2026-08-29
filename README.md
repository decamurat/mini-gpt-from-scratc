# MiniGPT

A small character-level language model I built with PyTorch to better understand
the main parts of a Transformer. The attention layers are implemented directly
with tensor operations instead of PyTorch's built-in Transformer classes.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Training

Run the following command from the project root:

```bash
python src/training.py
```

The training script reads the text from `data/train.txt`. When training is
finished, the model weights are saved to `checkpoints/model.pt`.

## Text generation

```bash
python src/generate.py
```

The prompt, temperature, and top-p settings can be changed at the top of
`src/generate.py`. This script loads the saved model without training it again.

## Project structure

- `src/config.py`: shared hyperparameters and project paths
- `src/tokenizer.py`: character-level encoding and decoding
- `src/dataset.py`: data loading, train/test split, and batch creation
- `src/attention.py`: attention layers and Transformer blocks
- `src/model.py`: MiniGPT architecture and autoregressive generation
- `src/training.py`: training, evaluation, and checkpoint saving
- `src/generate.py`: text generation from a saved checkpoint
