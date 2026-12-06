"""Format extraction layer.

This layer knows files and media, but deliberately knows nothing about chunk
boundaries or database routing. Those choices are supplied by the user.
"""

from __future__ import annotations

import base64
import io
import mimetypes
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from domain.metadata import sha256_bytes
from ingestion.format_extraction import document_text_from_payload


TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".log", ".json", ".jsonl",
    ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".sql", ".html",
    ".htm", ".css", ".scss", ".less", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",
    ".py", ".pyw", ".java", ".kt", ".kts", ".c", ".h", ".cc", ".cpp", ".cxx",
    ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".scala", ".sh", ".bash",
    ".zsh", ".fish", ".ps1", ".bat", ".cmd", ".vue", ".svelte", ".dart", ".lua",
    ".r", ".ex", ".exs", ".erl", ".hrl", ".fs", ".fsx", ".vb", ".pl", ".pm",
}
DOCUMENT_EXTENSIONS = {".pdf", ".docx"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".webm", ".ogg", ".flac", ".aac", ".wma"}
IGNORED_DIRECTORIES = {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "dist", "build", "__pycache__"}
DOCUMENT_MIME_TYPES = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
}


@dataclass(slots=True)
class PrimarySource:
    path: str
    text: str
    mime_type: str
    checksum: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PrimaryExtraction:
    name: str
    original_bytes: bytes
    original_content_type: str
    original_filename: str
    sources: list[PrimarySource]
    is_directory: bool = False

    @property
    def combined_text(self) -> str:
        return "\n\n".join(
            f"[Source: {source.path}]\n{source.text}" for source in self.sources if source.text.strip()
        )


class PrimaryExtractor:
    def __init__(self, extraction_ai, extraction_workers: int = 4) -> None:
        self.extraction_ai = extraction_ai
        self.extraction_workers = max(1, int(extraction_workers))
        self.max_file_bytes = int(os.environ.get("MAX_EXTRACT_FILE_BYTES", str(100 * 1024 * 1024)))

    def extract(self, payload: dict, progress=None) -> PrimaryExtraction:
        source_path = normalize_input_path(payload.get("path"))
        if source_path:
            path = Path(source_path).expanduser()
            if not path.is_absolute():
                path = path.resolve()
            if not path.exists():
                raise ValueError(f"Input path does not exist: {path}")
            return self._extract_directory(path, payload, progress) if path.is_dir() else self._extract_path(path, payload, progress)

        display_name = str(payload.get("name") or "Pasted document").strip() or "Pasted document"
        source_name = str(payload.get("source_name") or display_name).strip() or display_name
        encoded = payload.get("file_data")
        if encoded:
            try:
                raw = base64.b64decode(str(encoded), validate=True)
            except Exception as exc:
                raise ValueError("file_data must be valid base64.") from exc
        else:
            raw = str(payload.get("text") or "").encode("utf-8")
        if not raw:
            raise ValueError("Upload a file, provide a folder/file path, or paste text.")
        max_bytes = self._max_bytes(payload)
        if len(raw) > max_bytes:
            raise ValueError(f"Input exceeds the configured ingestion limit ({max_bytes} bytes).")
        mime = str(payload.get("mime_type") or mimetypes.guess_type(source_name)[0] or "text/plain")
        if progress:
            progress(0, 1, f"Extracting {display_name}")
        source = self._extract_bytes(source_name, raw, mime, payload, progress)
        if progress:
            progress(1, 1, f"Extracted {display_name}")
        return PrimaryExtraction(display_name, raw, mime, source_name, [source])

    def _extract_path(self, path: Path, payload: dict, progress=None) -> PrimaryExtraction:
        raw = path.read_bytes()
        max_bytes = self._max_bytes(payload)
        if len(raw) > max_bytes:
            raise ValueError(f"Input exceeds the configured ingestion limit ({max_bytes} bytes).")
        display_name = str(payload.get("name") or path.name).strip() or path.name
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if progress:
            progress(0, 1, f"Extracting {display_name}")
        source = self._extract_bytes(path.name, raw, mime, payload, progress)
        if progress:
            progress(1, 1, f"Extracted {display_name}")
        return PrimaryExtraction(display_name, raw, mime, path.name, [source])

    def _extract_directory(self, root: Path, payload: dict, progress=None) -> PrimaryExtraction:
        sources: list[PrimarySource] = []
        buffer = io.BytesIO()
        display_name = str(payload.get("name") or root.name).strip() or root.name
        paths = [
            path for path in sorted(root.rglob("*"))
            if path.is_file() and not any(part in IGNORED_DIRECTORIES for part in path.relative_to(root).parts)
        ]
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for index, path in enumerate(paths, 1):
                if progress:
                    progress(index - 1, max(1, len(paths)), f"Reading {path.relative_to(root)}")
                relative = path.relative_to(root).as_posix()
                try:
                    raw = path.read_bytes()
                except OSError:
                    continue
                if len(raw) > self._max_bytes(payload):
                    continue
                info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, raw)
                suffix = path.suffix.lower()
                if suffix not in TEXT_EXTENSIONS and suffix not in DOCUMENT_EXTENSIONS:
                    continue
                mime = mimetypes.guess_type(path.name)[0] or "text/plain"
                try:
                    sources.append(self._extract_bytes(relative, raw, mime, payload))
                except (UnicodeError, RuntimeError, ValueError):
                    continue
                finally:
                    if progress:
                        progress(index, max(1, len(paths)), f"Processed {path.relative_to(root)}")
        if not sources:
            raise ValueError(f"No supported text, document, or code files found under {root}.")
        archive_bytes = buffer.getvalue()
        return PrimaryExtraction(
            display_name, archive_bytes, "application/zip", f"{root.name}.zip", sources, True
        )

    def _extract_bytes(self, name: str, raw: bytes, mime: str, payload: dict, progress=None) -> PrimarySource:
        suffix = Path(name).suffix.lower()
        kind = infer_input_kind(name, mime, payload.get("file_type"))
        if kind == "text":
            text = self._decode_text(raw)
        else:
            encoded = base64.b64encode(raw).decode("ascii")
            if kind == "binary":
                raise ValueError(f"Unsupported input format: {suffix or mime}")
            adapted = dict(payload)
            adapted.update({"name": name, "file_data": encoded, "file_type": kind, "mime_type": mime})
            extraction_workers = max(
                1,
                min(
                    int(payload.get("extraction_workers", self.extraction_workers)),
                    32,
                ),
            )
            text = document_text_from_payload(
                adapted,
                self.extraction_ai,
                extraction_workers,
                progress,
            )
        return PrimarySource(
            path=name,
            text=text,
            mime_type=mime,
            checksum=sha256_bytes(raw),
            metadata={"extension": suffix, "size_bytes": len(raw)},
        )

    @staticmethod
    def _decode_text(raw: bytes) -> str:
        if b"\x00" in raw[:8192]:
            raise ValueError("Binary file cannot be decoded as text.")
        for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise UnicodeError("Text encoding could not be detected.")

    def _max_bytes(self, payload: dict) -> int:
        return max(1024, int(payload.get("max_file_bytes") or self.max_file_bytes))


def normalize_input_path(value) -> str:
    """Normalize pasted Windows paths without ever prefixing quoted absolutes."""
    raw = str(value or "").strip()
    for _ in range(2):
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {'"', "'"}:
            raw = raw[1:-1].strip()
    if raw.lower().startswith("file:///"):
        raw = raw[8:]
    return os.path.expandvars(raw.strip().strip('"').strip("'"))


def infer_input_kind(name: str, mime_type: str = "", declared_type: object = None) -> str:
    """Resolve an extraction kind from filename, MIME type, or a canonical API hint."""
    suffix = Path(str(name or "")).suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return "text"
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".docx":
        return "docx"
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"

    mime = str(mime_type or "").split(";", 1)[0].strip().lower()
    if mime.startswith("text/"):
        return "text"
    if mime in DOCUMENT_MIME_TYPES:
        return DOCUMENT_MIME_TYPES[mime]
    if mime.startswith("image/"):
        return "image"
    if mime.startswith("audio/"):
        return "audio"

    declared = str(declared_type or "").strip().lower()
    if declared in {"text", "pdf", "docx", "image", "audio"}:
        return declared
    if declared and declared != mime:
        return infer_input_kind("", declared)
    return "binary"
