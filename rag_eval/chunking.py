"""Comparable text chunking strategies with explicit overlap/size validation."""

from __future__ import annotations

import re

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _validate_window(size: int, overlap: int) -> None:
    if size <= 0:
        raise ValueError(f"size must be > 0, got {size}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")
    if overlap >= size:
        raise ValueError(f"overlap ({overlap}) must be < size ({size})")


def fixed_char_chunk(text: str, size: int, overlap: int = 0) -> list[str]:
    """Split text into fixed-length character windows with optional overlap."""
    _validate_window(size, overlap)
    cleaned = text.strip()
    if not cleaned:
        return []

    step = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        piece = cleaned[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(cleaned):
            break
        start += step
    return chunks


def fixed_word_chunk(text: str, size: int, overlap: int = 0) -> list[str]:
    """Split text into fixed-length word windows with optional overlap."""
    _validate_window(size, overlap)
    words = text.split()
    if not words:
        return []

    step = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
        start += step
    return chunks


def sentence_chunk(text: str, max_chars: int) -> list[str]:
    """Greedily pack sentences up to max_chars; split oversized sentences."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be > 0, got {max_chars}")
    cleaned = text.strip()
    if not cleaned:
        return []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(fixed_char_chunk(sentence, max_chars))
            continue

        candidate = sentence if not current else f"{current} {sentence}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)
    return chunks
