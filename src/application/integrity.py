"""Asset integrity check: find registered assets whose stored records are incomplete.

The check reads the asset registry and asks the object store whether each
manifest and original still exists. It reports problems and never changes data.
A caller that wants to act on the report, such as a repair, passes `on_report`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

INTERRUPTED = "interrupted"
MANIFEST_MISSING = "manifest_missing"
ORIGINAL_MISSING = "original_missing"

PENDING = "pending"
RUNNING = "running"
COMPLETE = "complete"
NOT_CHECKED = "not_checked"


class AssetRegistry(Protocol):
    def assets(self) -> list[dict]: ...


class ObjectPresence(Protocol):
    def exists(self, key: str) -> bool: ...


@dataclass(frozen=True)
class IntegrityPlane:
    """One data plane: its asset registry and its object store."""

    registry: AssetRegistry
    objects: ObjectPresence


@dataclass(frozen=True)
class IntegrityIssue:
    asset_id: str
    plane: str
    problem: str


@dataclass(frozen=True)
class IntegrityReport:
    status: str
    checked_at: float | None = None
    assets_checked: int = 0
    issues: tuple[IntegrityIssue, ...] = field(default_factory=tuple)
    error: str = ""

    def problems_for(self, plane: str, asset_id: str) -> list[str]:
        return [
            issue.problem
            for issue in self.issues
            if issue.plane == plane and issue.asset_id == asset_id
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "checked_at": self.checked_at,
            "assets_checked": self.assets_checked,
            "issues": [
                {"asset_id": issue.asset_id, "plane": issue.plane, "problem": issue.problem}
                for issue in self.issues
            ],
            "error": self.error,
        }


LogSink = Callable[..., object]


class AssetIntegrityChecker:
    """Checks every registered asset in each plane and keeps the latest report."""

    def __init__(
        self,
        planes: Mapping[str, IntegrityPlane],
        *,
        log: LogSink | None = None,
        clock: Callable[[], float] = time.time,
        on_report: Callable[[IntegrityReport], object] | None = None,
    ) -> None:
        self._planes = dict(planes)
        self._log = log
        self._on_report = on_report
        self._clock = clock
        self._lock = threading.Lock()
        self._report = IntegrityReport(status=PENDING)

    @property
    def report(self) -> IntegrityReport:
        with self._lock:
            return self._report

    def start(self) -> threading.Thread:
        """Run the check once in a background thread."""
        thread = threading.Thread(target=self.run, name="nimbus-integrity", daemon=True)
        thread.start()
        return thread

    def run(self, notify: bool = True) -> IntegrityReport:
        """Check every plane. With notify false, on_report is skipped, so a re-check after a repair never repairs again."""
        self._set(IntegrityReport(status=RUNNING))
        issues: list[IntegrityIssue] = []
        checked = 0
        try:
            for plane_name, plane in self._planes.items():
                for record in plane.registry.assets():
                    checked += 1
                    issues.extend(self._check_record(plane_name, plane, record))
        except Exception as error:
            report = IntegrityReport(
                status=NOT_CHECKED,
                checked_at=self._clock(),
                assets_checked=checked,
                issues=tuple(issues),
                error=f"{type(error).__name__}: {error}",
            )
        else:
            report = IntegrityReport(
                status=COMPLETE,
                checked_at=self._clock(),
                assets_checked=checked,
                issues=tuple(issues),
            )
        self._set(report)
        self._write_log(report)
        if notify and self._on_report is not None and report.status == COMPLETE:
            try:
                self._on_report(report)
            except Exception as error:  # noqa: BLE001 - the report stays valid when the follow-up fails
                if self._log is not None:
                    self._log("error", "integrity", "report_handler_failed", f"{type(error).__name__}: {error}")
        return report

    @staticmethod
    def _check_record(plane_name: str, plane: IntegrityPlane, record: dict) -> list[IntegrityIssue]:
        asset_id = str(record.get("asset_id") or "")
        manifest_key = str(record.get("manifest_key") or "")
        if not manifest_key:
            return [IntegrityIssue(asset_id, plane_name, INTERRUPTED)]
        found: list[IntegrityIssue] = []
        if not plane.objects.exists(manifest_key):
            found.append(IntegrityIssue(asset_id, plane_name, MANIFEST_MISSING))
        original_key = str(record.get("original_key") or "")
        if not original_key or not plane.objects.exists(original_key):
            found.append(IntegrityIssue(asset_id, plane_name, ORIGINAL_MISSING))
        return found

    def _set(self, report: IntegrityReport) -> None:
        with self._lock:
            self._report = report

    def _write_log(self, report: IntegrityReport) -> None:
        if self._log is None:
            return
        level = "info" if report.status == COMPLETE and not report.issues else "warning"
        if report.status == NOT_CHECKED:
            message = f"Asset integrity was not checked: {report.error}"
        else:
            message = (
                f"Asset integrity checked {report.assets_checked} assets "
                f"and found {len(report.issues)} issues"
            )
        self._log(
            level,
            "integrity",
            "asset_integrity_checked",
            message,
            context={
                "status": report.status,
                "assets_checked": report.assets_checked,
                "issues": len(report.issues),
                "problems": [issue.problem for issue in report.issues][:50],
            },
        )
