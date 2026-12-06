"""Strategy-driven chunking independent of persistence targets."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Sequence

from chunking.text import chunk_text, normalize_document_text, search_tokens
from domain.metadata import ChunkingStrategy, MetadataUnit, Relationship, stable_unit_id

if TYPE_CHECKING:
    from ingestion.primary import PrimaryExtraction, PrimarySource


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`])|\n+")


@dataclass(slots=True)
class Chunk:
    text: str
    title: str
    path: str
    unit_type: str = "chunk"
    parent_index: int | None = None
    attributes: dict | None = None


class ChunkingExtractor:
    """Turn primary text into canonical units using one explicit strategy."""

    def __init__(self, embed_text: Callable[[str], Sequence[float]] | None = None, llm=None, prompts=None) -> None:
        self.embed_text = embed_text
        self.llm = llm
        self.prompts = prompts

    def extract(
        self,
        strategy: ChunkingStrategy,
        primary: PrimaryExtraction,
        asset_id: str,
        version_id: str,
        storage_targets: Sequence[str],
        settings: dict | None = None,
    ) -> list[MetadataUnit]:
        options = dict(settings or {})
        chunks: list[Chunk] = []
        for source in primary.sources:
            source_chunks = self._source_chunks(strategy, source, options)
            offset = len(chunks)
            for chunk in source_chunks:
                if chunk.parent_index is not None:
                    chunk.parent_index += offset
            chunks.extend(source_chunks)
        if not chunks:
            chunks = [Chunk(primary.combined_text, primary.name, primary.name, "document")]
        return self.build_units(chunks, strategy.value, asset_id, version_id, storage_targets)

    def build_units(
        self,
        chunks: Sequence[Chunk],
        strategy_name: str,
        asset_id: str,
        version_id: str,
        storage_targets: Sequence[str],
    ) -> list[MetadataUnit]:
        """Turn ordered chunks into canonical units with stable ids and NEXT, PART_OF, and PARENT_OF links."""
        targets = list(storage_targets)
        units: list[MetadataUnit] = []
        for ordinal, chunk in enumerate(chunks, 1):
            logical_path = f"{chunk.path}:{ordinal}"
            unit_id = stable_unit_id(asset_id, logical_path, chunk.unit_type, ordinal)
            parent_unit_id = None
            if chunk.parent_index is not None and 0 <= chunk.parent_index < len(units):
                parent_unit_id = units[chunk.parent_index].unit_id
            words = chunk.text.split()
            title = (chunk.title or f"Chunk {ordinal}").strip()[:300]
            summary = " ".join(words[:48]).strip()
            unit = MetadataUnit(
                asset_id=asset_id,
                unit_id=unit_id,
                version_id=version_id,
                chunking_strategy=strategy_name,
                unit_type=chunk.unit_type,
                title=title,
                summary=summary,
                content=chunk.text.strip(),
                keywords=list(dict.fromkeys(search_tokens(f"{title} {summary}", 3)))[:24],
                hierarchy_path=[chunk.path, title],
                parent_unit_id=parent_unit_id,
                location={"path": chunk.path, "ordinal": ordinal},
                primary_store=targets[0],
                storage_targets=targets,
                attributes={"chunking_strategy": strategy_name, **(chunk.attributes or {})},
            )
            if parent_unit_id and chunk.parent_index is not None:
                unit.relationships.append(Relationship("PART_OF", parent_unit_id))
                units[chunk.parent_index].relationships.append(Relationship("PARENT_OF", unit_id))
            if units and chunk.parent_index is None:
                units[-1].relationships.append(Relationship("NEXT", unit_id))
            units.append(unit)
        return units

    def _source_chunks(self, strategy: ChunkingStrategy, source: PrimarySource, options: dict) -> list[Chunk]:
        text = normalize_document_text(source.text)
        if not text:
            return []
        name = source.path
        if strategy is ChunkingStrategy.NO_CHUNKING:
            return [Chunk(text, name, name, "document")]
        if strategy is ChunkingStrategy.FIXED_SIZE:
            parts = chunk_text(text, self._int(options, "fixed_size_words", 260), 0)
        elif strategy is ChunkingStrategy.SENTENCE:
            parts = self._pack(self._sentences(text), self._int(options, "sentence_max_words", 220))
        elif strategy is ChunkingStrategy.PARAGRAPH:
            parts = self._paragraphs(text, self._int(options, "paragraph_max_words", 320))
        elif strategy is ChunkingStrategy.RECURSIVE:
            parts = self._recursive(text, self._int(options, "recursive_max_words", 260))
        elif strategy is ChunkingStrategy.SEMANTIC:
            parts = self._semantic(
                text,
                float(options.get("semantic_similarity_threshold", 0.62)),
                self._int(options, "semantic_max_words", 300),
            )
        elif strategy is ChunkingStrategy.STRUCTURE_AWARE:
            return self._structure_aware(source, self._int(options, "structure_max_words", 360))
        elif strategy is ChunkingStrategy.SLIDING_WINDOW:
            size = self._int(options, "sliding_window_words", 260)
            overlap = min(size - 1, self._int(options, "sliding_window_overlap", 60))
            parts = chunk_text(text, size, overlap)
        elif strategy is ChunkingStrategy.PARENT_CHILD:
            return self._parent_child(source, options)
        elif strategy is ChunkingStrategy.AGENTIC:
            parts = self._agentic(text, name, self._int(options, "agentic_max_chunks", 24))
        elif strategy is ChunkingStrategy.QUERY_AWARE:
            parts = self._query_aware(text, options)
        else:  # pragma: no cover - exhaustive enum guard
            raise ValueError(f"Unsupported chunking strategy: {strategy.value}")
        return [Chunk(part, f"{name} · {index}", name) for index, part in enumerate(parts, 1) if part.strip()]

    @staticmethod
    def _int(options: dict, key: str, default: int) -> int:
        return max(1, int(options.get(key) or default))

    @staticmethod
    def _sentences(text: str) -> list[str]:
        return [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]

    @staticmethod
    def _pack(parts: list[str], max_words: int) -> list[str]:
        result: list[str] = []
        current: list[str] = []
        count = 0
        for part in parts:
            words = part.split()
            if current and count + len(words) > max_words:
                result.append(" ".join(current))
                current, count = [], 0
            if len(words) > max_words:
                result.extend(chunk_text(part, max_words, 0))
                continue
            current.append(part)
            count += len(words)
        if current:
            result.append(" ".join(current))
        return result

    def _paragraphs(self, text: str, max_words: int) -> list[str]:
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        result: list[str] = []
        for paragraph in paragraphs:
            result.extend(chunk_text(paragraph, max_words, 0) if len(paragraph.split()) > max_words else [paragraph])
        return result

    def _recursive(self, text: str, max_words: int) -> list[str]:
        if len(text.split()) <= max_words:
            return [text]
        for separator in ("\n\n", "\n", ". ", "; ", ", ", " "):
            parts = [part.strip() for part in text.split(separator) if part.strip()]
            if len(parts) <= 1:
                continue
            rebuilt = [part + (separator.strip() if separator not in {"\n", "\n\n", " "} else "") for part in parts]
            packed = self._pack(rebuilt, max_words)
            if packed and all(len(part.split()) <= max_words for part in packed):
                return packed
        return chunk_text(text, max_words, 0)

    def _semantic(self, text: str, threshold: float, max_words: int) -> list[str]:
        sentences = self._sentences(text)
        if len(sentences) < 2 or not self.embed_text:
            return self._pack(sentences, max_words)
        sentences = sentences[:500]
        owner = getattr(self.embed_text, "__self__", None)
        batch = getattr(owner, "embed_texts", None)
        try:
            vectors = list(batch(sentences)) if batch else [self.embed_text(sentence) for sentence in sentences]
        except Exception:
            return self._pack(sentences, max_words)
        groups: list[list[str]] = [[sentences[0]]]
        word_count = len(sentences[0].split())
        for index in range(1, len(sentences)):
            similarity = self._cosine(vectors[index - 1], vectors[index])
            size = len(sentences[index].split())
            if similarity < threshold or word_count + size > max_words:
                groups.append([])
                word_count = 0
            groups[-1].append(sentences[index])
            word_count += size
        return [" ".join(group) for group in groups if group]

    @staticmethod
    def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        norm_left = math.sqrt(sum(a * a for a in left)) or 1.0
        norm_right = math.sqrt(sum(b * b for b in right)) or 1.0
        return dot / (norm_left * norm_right)

    def _structure_aware(self, source: PrimarySource, max_words: int) -> list[Chunk]:
        text = normalize_document_text(source.text)
        lines = text.splitlines()
        sections: list[tuple[str, list[str]]] = []
        title = source.path
        body: list[str] = []
        for line in lines:
            heading = re.match(r"^\s{0,3}#{1,6}\s+(.+)$", line)
            code_symbol = re.match(r"^\s*(?:async\s+def|def|class|function|interface|type)\s+([A-Za-z_][\w.]*)", line)
            match = heading or code_symbol
            if match:
                if body:
                    sections.append((title, body))
                title = match.group(1).strip()
                body = [line]
            else:
                body.append(line)
        if body:
            sections.append((title, body))
        chunks: list[Chunk] = []
        for section_title, section_lines in sections:
            section = "\n".join(section_lines).strip()
            for index, part in enumerate(self._recursive(section, max_words), 1):
                chunks.append(Chunk(part, section_title, source.path, "section", attributes={"section": section_title, "part": index}))
        return chunks

    def _parent_child(self, source: PrimarySource, options: dict) -> list[Chunk]:
        parent_words = self._int(options, "parent_chunk_words", 700)
        child_words = min(parent_words, self._int(options, "child_chunk_words", 180))
        parents = self._recursive(normalize_document_text(source.text), parent_words)
        chunks: list[Chunk] = []
        for parent_number, parent in enumerate(parents, 1):
            parent_index = len(chunks)
            chunks.append(Chunk(parent, f"{source.path} · parent {parent_number}", source.path, "parent"))
            for child_number, child in enumerate(self._recursive(parent, child_words), 1):
                chunks.append(Chunk(
                    child, f"{source.path} · parent {parent_number} · child {child_number}",
                    source.path, "child", parent_index=parent_index,
                ))
        return chunks

    def _agentic(self, text: str, name: str, max_chunks: int) -> list[str]:
        if not self.llm or not self.prompts:
            return self._recursive(text, 300)
        try:
            response = self.llm.chat(
                [
                    {
                        "role": "system",
                        "content": self.prompts.system(
                            "ingestion/chunking/agentic_chunking_system"
                        ),
                    },
                    {"role": "user", "content": self.prompts.render(
                        "ingestion/chunking/agentic_chunking_request",
                        document_name=name,
                        max_chunks=max_chunks,
                        document=text[:120000],
                    )},
                ],
                max_tokens=min(12000, max(1200, max_chunks * 450)),
                temperature=0.2,
            )
            clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip(), flags=re.IGNORECASE)
            data = json.loads(clean)
            values = data.get("chunks") if isinstance(data, dict) else data
            chunks = [str(item.get("content") if isinstance(item, dict) else item).strip() for item in (values or [])]
            chunks = [chunk for chunk in chunks if chunk]
            return chunks[:max_chunks] or self._recursive(text, 300)
        except Exception:
            return self._recursive(text, 300)

    def _query_aware(self, text: str, options: dict) -> list[str]:
        patterns = options.get("query_patterns") or []
        if isinstance(patterns, str):
            patterns = [part.strip() for part in re.split(r"[\n,]+", patterns) if part.strip()]
        max_words = self._int(options, "query_aware_max_words", 300)
        chunks = self._paragraphs(text, max_words)
        if not patterns:
            return chunks
        tokens = set(search_tokens(" ".join(map(str, patterns)), 3))
        result: list[str] = []
        pending: list[str] = []
        pending_words = 0
        for chunk in chunks:
            words = len(chunk.split())
            focused = bool(tokens.intersection(search_tokens(chunk, 3)))
            if focused:
                if pending:
                    result.append("\n\n".join(pending))
                    pending, pending_words = [], 0
                result.append(chunk)
            elif pending and pending_words + words > max_words:
                result.append("\n\n".join(pending))
                pending, pending_words = [chunk], words
            else:
                pending.append(chunk)
                pending_words += words
        if pending:
            result.append("\n\n".join(pending))
        return result
