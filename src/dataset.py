import torch

from config import BATCH_SIZE, BLOCK_SIZE, DATA_PATH
from tokenizer import encode


def load_training_text():
    return DATA_PATH.read_text(encoding="utf-8")


text = load_training_text()
data = torch.tensor(encode(text), dtype=torch.long)

# Metnin son yüzde 10'luk kısmını test için ayırıyoruz.
split_index = int(0.9 * len(data))
train_data = data[:split_index]
test_data = data[split_index:]


def get_batch(
    source_data,
    batch_size=BATCH_SIZE,
    block_size=BLOCK_SIZE,
):
    if len(source_data) <= block_size:
        raise ValueError("Batch üretmek için veri block_size değerinden uzun olmalı")

    start_indices = torch.randint(
        0,
        len(source_data) - block_size,
        (batch_size,),
    )
    inputs = torch.stack(
        [source_data[index : index + block_size] for index in start_indices]
    )
    # Target aynı parçanın bir karakter sağa kaydırılmış hali.
    targets = torch.stack(
        [source_data[index + 1 : index + block_size + 1] for index in start_indices]
    )
    return inputs, targets
