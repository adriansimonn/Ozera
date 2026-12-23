"""
BPE Tokenizer for Ozera models.

Uses GPT-2's tokenizer (via tiktoken) for efficient subword tokenization.
"""

import re

import tiktoken
from typing import Iterator, List, Union

# GPT-2's tokens, <|endoftext|> included
VOCAB_SIZE = 50257

# A longer text is encoded in pieces of one to two times this many characters, so that the time
# and memory it takes grow with its length, whatever it is made of
PIECE_CHARS = 20_000

# Two characters a text can be cut between without changing a token. GPT-2's pattern splits a text
# into words, numbers, signs and white space, which are encoded one by one, and starts a new one
# here whatever else is around: at white space after anything else, at a sign after a letter or a
# digit (but not at "|", which follows a letter inside <|endoftext|>), at a digit after a letter,
# and at Chinese and Japanese punctuation, whose texts have no spaces. Only characters that every
# version of Unicode puts in the same class are named.
_CUT = re.compile(
    r"\S[ \t\r\n]"
    r"|[0-9A-Za-z][!-/:-@\[-`{}~]"
    r"|[A-Za-z][0-9]"
    r"|[ぁ-ゖァ-ヺ一-龥][、。，！？]"
)


def pieces(text: str, chars: int) -> Iterator[str]:
    """
    A text in pieces of `chars` to twice as many characters: cut where that changes no token
    (_CUT), and anywhere only where `chars` characters hold no such place (an endless word, say).
    """
    start = 0
    while len(text) - start > chars:
        end = start + chars
        place = _CUT.search(text, end - 1, end + chars)
        end = place.start() + 1 if place else end + chars
        yield text[start:end]
        start = end
    yield text[start:]


class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer using GPT-2's vocabulary.

    Much more efficient than character-level tokenization.
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE):
        """
        Initialize BPE tokenizer.

        Args:
            vocab_size: Size of vocabulary (50257 for GPT-2)
        """
        # Use GPT-2's tokenizer
        self.tokenizer = tiktoken.get_encoding("gpt2")
        self.vocab_size = vocab_size

        # Special tokens
        self.pad_token_id = 50256  # <|endoftext|>
        self.eos_token_id = 50256  # <|endoftext|>

    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text

        Returns:
            List of token IDs
        """
        ids: List[int] = []
        for piece in pieces(text, PIECE_CHARS):
            ids += self.tokenizer.encode(piece, allowed_special="all")
        return ids

    def count(self, text: str) -> int:
        """
        How many tokens a text has, without keeping them (a large file's take gigabytes as a list).

        Args:
            text: Input text

        Returns:
            Number of token IDs encode gives
        """
        return sum(len(self.tokenizer.encode(piece, allowed_special="all")) for piece in pieces(text, PIECE_CHARS))

    def decode(self, token_ids: Union[List[int], List[List[int]]]) -> str:
        """
        Decode token IDs to text.

        Args:
            token_ids: Token IDs (can be list or list of lists)

        Returns:
            Decoded text
        """
        if isinstance(token_ids[0], list):
            # Batch decoding
            return [self.tokenizer.decode(ids, errors='ignore') for ids in token_ids]
        else:
            # Filter out invalid token IDs and decode with error handling
            valid_ids = [tid for tid in token_ids if 0 <= tid < self.vocab_size]
            return self.tokenizer.decode(valid_ids, errors='ignore')

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        """
        Encode multiple texts.

        Args:
            texts: List of texts

        Returns:
            List of token ID lists
        """
        return [self.encode(text) for text in texts]

    def __len__(self):
        """Return vocabulary size."""
        return self.vocab_size


def get_tokenizer(vocab_size: int = VOCAB_SIZE) -> BPETokenizer:
    """
    Get BPE tokenizer instance.

    Args:
        vocab_size: Vocabulary size

    Returns:
        BPETokenizer instance
    """
    return BPETokenizer(vocab_size)


if __name__ == "__main__":
    # Test tokenizer
    tokenizer = get_tokenizer()

    test_text = "Hello world! This is a test of the BPE tokenizer."
    print(f"Original text: {test_text}")

    # Encode
    tokens = tokenizer.encode(test_text)
    print(f"Tokens: {tokens}")
    print(f"Number of tokens: {len(tokens)}")

    # Decode
    decoded = tokenizer.decode(tokens)
    print(f"Decoded text: {decoded}")

    assert decoded == test_text, "Encoding/decoding mismatch!"
    print("\nTokenizer test passed!")
