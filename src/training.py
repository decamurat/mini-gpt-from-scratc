import torch
import torch.nn as nn

from config import (
    BLOCK_SIZE,
    CHECKPOINT_DIR,
    CHECKPOINT_PATH,
    D_MODEL,
    EVALUATION_BATCHES,
    LEARNING_RATE,
    LOG_INTERVAL,
    N_LAYERS,
    NUM_HEADS,
    TRAIN_STEPS,
)
from dataset import get_batch, test_data, train_data
from model import MiniGPT
from tokenizer import vocab_size


model = MiniGPT(
    vocab_size=vocab_size,
    d_model=D_MODEL,
    block_size=BLOCK_SIZE,
    n_layers=N_LAYERS,
    num_heads=NUM_HEADS,
)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)


def training_step():
    model.train()
    input_batch, target_batch = get_batch(train_data)

    optimizer.zero_grad()
    logits = model(input_batch)

    # CrossEntropyLoss için batch ve zaman eksenlerini birleştiriyoruz.
    batch_size, sequence_length, current_vocab_size = logits.shape
    loss = criterion(
        logits.reshape(batch_size * sequence_length, current_vocab_size),
        target_batch.reshape(batch_size * sequence_length),
    )

    loss.backward()
    optimizer.step()
    return loss


def evaluate(num_batches=EVALUATION_BATCHES):
    was_training = model.training
    model.eval()
    losses = []

    with torch.no_grad():
        for _ in range(num_batches):
            input_batch, target_batch = get_batch(test_data)
            logits = model(input_batch)
            batch_size, sequence_length, current_vocab_size = logits.shape
            loss = criterion(
                logits.reshape(
                    batch_size * sequence_length,
                    current_vocab_size,
                ),
                target_batch.reshape(batch_size * sequence_length),
            )
            losses.append(loss.item())

    model.train(was_training)
    return sum(losses) / len(losses)


def train():
    print("Training...")

    for step in range(1, TRAIN_STEPS + 1):
        loss = training_step()
        if step % LOG_INTERVAL == 0:
            print(f"Step: {step}, Loss: {loss.item():.4f}")

    average_test_loss = evaluate()
    print(f"Avg Test Loss: {average_test_loss:.4f}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Checkpoint saved: {CHECKPOINT_PATH}")


# Dosya import edilirse eğitim kendiliğinden başlamaz.
if __name__ == "__main__":
    train()
