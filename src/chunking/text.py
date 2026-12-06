"""Small text helpers shared by chunking strategies."""

import re


SEARCH_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[.$:-][A-Za-z0-9_]+)*")


def search_tokens(text: str, minimum_length: int = 2) -> list[str]:
    """Tokenize search text while discarding terminal punctuation.

    Internal separators remain meaningful for names such as ``v0.5.0``,
    ``foo.bar``, and ``pre-commit``; trailing prose punctuation never becomes
    part of the token identity.
    """
    minimum = max(1, int(minimum_length))
    return [token.lower() for token in SEARCH_TOKEN_RE.findall(str(text or "")) if len(token) >= minimum]


def normalize_document_text(text: str) -> str:
    value = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    value = "\n".join(line.rstrip() for line in value.splitlines())
    return re.sub(r"\n{4,}", "\n\n\n", value).strip()


def chunk_text(text: str, max_words: int = 260, overlap: int = 45) -> list[str]:
    words = normalize_document_text(text).split()
    if not words:
        return []
    size = max(20, int(max_words))
    shared = max(0, min(int(overlap), size - 1))
    step = size - shared
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + size])
        if chunk:
            chunks.append(chunk)
        if start + size >= len(words):
            break
    return chunks
