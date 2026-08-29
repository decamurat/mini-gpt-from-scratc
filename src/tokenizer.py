from collections.abc import Iterable


# Bu sırayı değiştirmek eski checkpoint'lerdeki token eşleşmesini bozar.
VOCABULARY = tuple(
    "\n \"'+,-.01234568;=ABCDEFGHIJKLMNOPQRSTUVWY_"
    "abcdefghijklmnopqrstuvwxyzÇÖÜçöüğİış"
)
stoi = {character: index for index, character in enumerate(VOCABULARY)}
itos = {index: character for index, character in enumerate(VOCABULARY)}
vocab_size = len(VOCABULARY)


def encode(text: str) -> list[int]:
    try:
        return [stoi[character] for character in text]
    except KeyError as error:
        character = error.args[0]
        raise ValueError(f"Vocabulary dışında karakter: {character!r}") from error


def decode(token_ids: Iterable[int]) -> str:
    try:
        return "".join(itos[token_id] for token_id in token_ids)
    except KeyError as error:
        token_id = error.args[0]
        raise ValueError(f"Vocabulary dışında token ID: {token_id}") from error
