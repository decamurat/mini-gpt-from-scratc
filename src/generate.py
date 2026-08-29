import torch

from config import (
    BLOCK_SIZE,
    CHECKPOINT_PATH,
    D_MODEL,
    N_LAYERS,
    NUM_HEADS,
)
from model import MiniGPT
from tokenizer import decode, encode, vocab_size


prompt = "Yapay zeka "
max_new_token = 100
temperature = 0.7
top_p = 0.9
greedy = False


def main():
    model = MiniGPT(
        vocab_size=vocab_size,
        d_model=D_MODEL,
        block_size=BLOCK_SIZE,
        n_layers=N_LAYERS,
        num_heads=NUM_HEADS,
    )
    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()

    prompt_ids = encode(prompt)
    # Model batch beklediği için prompt şekli [1, T].
    input_tokens = torch.tensor([prompt_ids], dtype=torch.long)

    with torch.no_grad():
        generated = model.generate(
            input_tokens,
            max_new_token=max_new_token,
            temperature=temperature,
            top_p=top_p,
            greedy=greedy,
        )

    print("Generated:")
    print(decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
