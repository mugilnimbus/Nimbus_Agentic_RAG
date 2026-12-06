"""Single loader for every model prompt and agent policy."""

from __future__ import annotations

import json
import re
import hashlib
import tempfile
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path


class PromptRepository:
    """Loads prompt assets and renders explicit ``{{variable}}`` placeholders."""

    TOKEN = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")

    SUPPORTED_SUFFIXES = {".md": "prompt", ".json": "policy"}
    MAX_CONTENT_CHARS = 200_000

    def __init__(self, root: Path | None = None, override_root: Path | None = None) -> None:
        self.root = (root or Path(__file__).resolve().parent).resolve()
        self.override_root = override_root.resolve() if override_root else None
        self._write_lock = threading.RLock()

    @lru_cache(maxsize=64)
    def text(self, name: str) -> str:
        path = self._path(name, ".md")
        return path.read_text(encoding="utf-8").strip()

    @lru_cache(maxsize=16)
    def policy(self, name: str) -> dict:
        path = self._path(name, ".json")
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Prompt policy must be a JSON object: {name}")
        return value

    def render(self, name: str, **values: object) -> str:
        template = self.text(name)
        required = set(self.TOKEN.findall(template))
        missing = sorted(required.difference(values))
        if missing:
            raise ValueError(f"Missing prompt values for {name}: {', '.join(missing)}")
        return self.TOKEN.sub(lambda match: str(values[match.group(1)]), template)

    def system(self, task: str | None = None) -> str:
        """Return the shared Nimbus system prompt plus optional task rules."""
        base = self.text("assistant/nimbus_system")
        return f"{base}\n\nTask-specific rules:\n{self.text(task)}" if task else base

    def catalog(self) -> list[dict]:
        """Return every editable prompt asset and its effective runtime content."""
        paths = sorted(
            (
                path
                for suffix in self.SUPPORTED_SUFFIXES
                for path in self.root.rglob(f"*{suffix}")
                if path.is_file()
            ),
            key=lambda path: path.relative_to(self.root).as_posix(),
        )
        return [self.prompt(path.relative_to(self.root).as_posix()) for path in paths]

    def prompt(self, identifier: str) -> dict:
        default_path = self._asset_path(identifier)
        relative = default_path.relative_to(self.root)
        override_path = self._override_path(relative)
        effective_path = override_path if override_path and override_path.is_file() else default_path
        content = effective_path.read_text(encoding="utf-8").strip()
        prompt_id = relative.as_posix()
        parts = relative.parts
        return {
            "id": prompt_id,
            "name": relative.stem.replace("_", " ").replace("-", " ").title(),
            "group": parts[0].replace("_", " ").replace("-", " ").title() if len(parts) > 1 else "General",
            "kind": self.SUPPORTED_SUFFIXES[relative.suffix.lower()],
            "content": content,
            "placeholders": sorted(set(self.TOKEN.findall(content))),
            "source": "custom" if effective_path != default_path else "default",
            "revision": self._revision(content),
            "character_count": len(content),
            "updated_at": datetime.fromtimestamp(
                effective_path.stat().st_mtime, tz=timezone.utc
            ).isoformat(),
        }

    def update(self, identifier: str, content: object, expected_revision: str | None = None) -> dict:
        """Validate and persist an editable override for a known prompt asset."""
        if self.override_root is None:
            raise ValueError("Prompt editing is not configured.")
        if not isinstance(content, str):
            raise ValueError("Prompt content must be text.")
        normalized = content.strip()
        if not normalized:
            raise ValueError("Prompt content cannot be empty.")
        if len(normalized) > self.MAX_CONTENT_CHARS:
            raise ValueError(
                f"Prompt content cannot exceed {self.MAX_CONTENT_CHARS:,} characters."
            )

        with self._write_lock:
            current = self.prompt(identifier)
            self._check_revision(current, expected_revision)
            default_path = self._asset_path(identifier)
            default_content = default_path.read_text(encoding="utf-8").strip()
            expected_tokens = set(self.TOKEN.findall(default_content))
            actual_tokens = set(self.TOKEN.findall(normalized))
            if actual_tokens != expected_tokens:
                missing = sorted(expected_tokens - actual_tokens)
                added = sorted(actual_tokens - expected_tokens)
                details = []
                if missing:
                    details.append(f"missing: {', '.join(missing)}")
                if added:
                    details.append(f"unexpected: {', '.join(added)}")
                raise ValueError(
                    "Template variables must remain unchanged"
                    + (f" ({'; '.join(details)})" if details else ".")
                )
            if default_path.suffix.lower() == ".json":
                value = json.loads(normalized)
                if not isinstance(value, dict):
                    raise ValueError("Prompt policy must be a JSON object.")

            relative = default_path.relative_to(self.root)
            override_path = self._override_path(relative)
            assert override_path is not None
            override_path.parent.mkdir(parents=True, exist_ok=True)
            self._atomic_write(override_path, f"{normalized}\n")
            self._clear_caches()
            return self.prompt(identifier)

    def reset(self, identifier: str, expected_revision: str | None = None) -> dict:
        """Remove an override and restore the checked-in default prompt."""
        if self.override_root is None:
            raise ValueError("Prompt editing is not configured.")
        with self._write_lock:
            current = self.prompt(identifier)
            self._check_revision(current, expected_revision)
            default_path = self._asset_path(identifier)
            override_path = self._override_path(default_path.relative_to(self.root))
            if override_path and override_path.is_file():
                override_path.unlink()
                self._remove_empty_override_directories(override_path.parent)
            self._clear_caches()
            return self.prompt(identifier)

    def _path(self, name: str, suffix: str) -> Path:
        identifier = Path(name.replace("\\", "/")).with_suffix(suffix).as_posix()
        default_path = self._asset_path(identifier)
        override_path = self._override_path(default_path.relative_to(self.root))
        return override_path if override_path and override_path.is_file() else default_path

    def _asset_path(self, identifier: str) -> Path:
        normalized = str(identifier or "").strip().replace("\\", "/")
        relative = Path(normalized)
        if (
            not normalized
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix.lower() not in self.SUPPORTED_SUFFIXES
        ):
            raise ValueError(f"Invalid prompt ID: {identifier}")
        path = (self.root / relative).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Prompt escapes repository: {identifier}") from exc
        if not path.is_file():
            raise ValueError(f"Prompt asset not found: {identifier}")
        return path

    def _override_path(self, relative: Path) -> Path | None:
        if self.override_root is None:
            return None
        path = (self.override_root / relative).resolve()
        try:
            path.relative_to(self.override_root)
        except ValueError as exc:
            raise ValueError(f"Prompt override escapes repository: {relative}") from exc
        return path

    @staticmethod
    def _revision(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def _check_revision(current: dict, expected_revision: str | None) -> None:
        if expected_revision and expected_revision != current["revision"]:
            raise ValueError(
                "This prompt changed after it was loaded. Reload it before saving."
            )

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        temporary_name = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary.write(content)
                temporary_name = temporary.name
            Path(temporary_name).replace(path)
        finally:
            if temporary_name:
                temporary_path = Path(temporary_name)
                if temporary_path.exists():
                    temporary_path.unlink()

    def _clear_caches(self) -> None:
        self.text.cache_clear()
        self.policy.cache_clear()

    def _remove_empty_override_directories(self, directory: Path) -> None:
        assert self.override_root is not None
        current = directory
        while current != self.override_root:
            try:
                current.rmdir()
            except OSError:
                break
            current = current.parent
