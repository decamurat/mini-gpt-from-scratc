import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_head = d_model // num_heads
        self.q_proj = nn.Linear(d_model, self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, self.d_head, bias=False)

    def forward(self, x):
        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)

        scores = query @ key.transpose(-2, -1)
        scores = scores / (self.d_head**0.5)

        sequence_length = x.size(1)
        # Gelecekteki karakterler attention hesabına girmesin.
        mask = torch.tril(
            torch.ones(sequence_length, sequence_length, device=x.device)
        )
        scores = scores.masked_fill(mask == 0, float("-inf"))

        attention = torch.softmax(scores, dim=-1)
        return attention @ value


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, block_size):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.block_size = block_size
        self.d_head = d_model // num_heads
        self.heads = nn.ModuleList(
            [CausalSelfAttention(d_model, num_heads) for _ in range(num_heads)]
        )
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        head_outputs = [head(x) for head in self.heads]
        # Head çıktılarını tekrar d_model boyutunda bir araya getiriyoruz.
        concatenated = torch.cat(head_outputs, dim=-1)
        return self.out_proj(concatenated)


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        x = self.fc1(x)
        x = self.gelu(x)
        return self.fc2(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mha = MultiHeadAttention(d_model, num_heads, block_size)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        return x + self.ffn(self.ln2(x))
