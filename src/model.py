import torch
import torch.nn as nn

from attention import TransformerBlock


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, block_size, n_layers, num_heads):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.block_size = block_size
        self.num_heads = num_heads

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, num_heads, block_size)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        _, sequence_length = x.shape
        positions = torch.arange(sequence_length, device=x.device)
        token_embeddings = self.tok_emb(x)
        position_embeddings = self.pos_emb(positions)
        x = token_embeddings + position_embeddings

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        return self.lm_head(x)

    def generate(
        self,
        x,
        max_new_token,
        temperature,
        top_p,
        greedy=False,
    ):
        for _ in range(max_new_token):
            # Positional embedding sınırını aşmamak için son context yeterli.
            x_conditioned = x[:, -self.block_size :]
            logits = self(x_conditioned)
            last_logits = logits[:, -1, :]

            if greedy:
                next_token = torch.argmax(last_logits, dim=-1, keepdim=True)
            else:
                last_logits = last_logits / temperature
                probabilities = torch.softmax(last_logits, dim=-1)
                sorted_probabilities, sorted_indices = torch.sort(
                    probabilities,
                    descending=True,
                    dim=-1,
                )
                cumulative_probabilities = torch.cumsum(
                    sorted_probabilities,
                    dim=-1,
                )
                sorted_mask = cumulative_probabilities > top_p
                # Eşiği geçen ilk tokenı da adaylar arasında bırakıyoruz.
                sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
                sorted_mask[:, 0] = False
                sorted_probabilities = sorted_probabilities.masked_fill(
                    sorted_mask,
                    0.0,
                )
                sorted_probabilities = sorted_probabilities / (
                    sorted_probabilities.sum(dim=-1, keepdim=True)
                )
                samples = torch.multinomial(sorted_probabilities, num_samples=1)
                next_token = torch.gather(
                    sorted_indices,
                    dim=-1,
                    index=samples,
                )

            x = torch.cat((x, next_token), dim=-1)

        return x
