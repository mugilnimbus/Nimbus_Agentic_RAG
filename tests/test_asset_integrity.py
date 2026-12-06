"""Contract tests for nimbus.app.integrity, the asset integrity check."""

from types import SimpleNamespace

import pytest
from minio.error import S3Error

from application.integrity import (
    INTERRUPTED,
    MANIFEST_MISSING,
    ORIGINAL_MISSING,
    AssetIntegrityChecker,
    IntegrityPlane,
)
from storage.objects import FileStore, ObjectNotFound


def row(asset_id: str, manifest_key: str = "m.json", original_key: str = "o.md") -> dict:
    return {"asset_id": asset_id, "manifest_key": manifest_key, "original_key": original_key}


class FakeRegistry:
    """Stands in for the PostgreSQL asset registry, an outside service."""

    def __init__(self, rows: list[dict], error: Exception | None = None) -> None:
        self.rows = rows
        self.error = error

    def assets(self) -> list[dict]:
        if self.error:
            raise self.error
        return self.rows


class FakeObjects:
    """Stands in for MinIO, an outside service. It records each key it is asked about."""

    def __init__(self, present: set[str]) -> None:
        self.present = present
        self.asked: list[str] = []

    def exists(self, key: str) -> bool:
        self.asked.append(key)
        return key in self.present


def checker(rows: list[dict], present: set[str], log=None) -> tuple[AssetIntegrityChecker, FakeObjects]:
    objects = FakeObjects(present)
    planes = {"main": IntegrityPlane(FakeRegistry(rows), objects)}
    return AssetIntegrityChecker(planes, log=log, clock=lambda: 100.0), objects


def problems(report) -> list[tuple[str, str, str]]:
    return sorted((issue.plane, issue.asset_id, issue.problem) for issue in report.issues)


def test_integrity_report_is_pending_before_the_first_run():
    # nimbus.app.integrity.report: no result exists until the check has run
    integrity, _ = checker([row("a1")], {"m.json", "o.md"})
    assert integrity.report.status == "pending", integrity.report


def test_integrity_pointer_empty_flags_interrupted_without_a_stat():
    # nimbus.app.integrity.pointer: otherwise (key empty) -> flag as interrupted
    integrity, objects = checker([row("a1", manifest_key="")], set())
    report = integrity.run()
    assert problems(report) == [("main", "a1", INTERRUPTED)]
    assert objects.asked == [], f"expected no object stat, got {objects.asked}"


def test_integrity_both_objects_present_reports_no_issue():
    # nimbus.app.integrity.present: both exist -> report with no issue
    integrity, _ = checker([row("a1")], {"m.json", "o.md"})
    report = integrity.run()
    assert (report.status, report.assets_checked, report.issues) == ("complete", 1, ())


def test_integrity_missing_manifest_flags_manifest_missing():
    # nimbus.app.integrity.present: otherwise (manifest missing) -> flag
    integrity, _ = checker([row("a1")], {"o.md"})
    assert problems(integrity.run()) == [("main", "a1", MANIFEST_MISSING)]


def test_integrity_missing_original_flags_original_missing():
    # nimbus.app.integrity.present: otherwise (original missing) -> flag
    integrity, _ = checker([row("a1")], {"m.json"})
    assert problems(integrity.run()) == [("main", "a1", ORIGINAL_MISSING)]


def test_integrity_checks_the_main_and_evaluation_planes():
    # nimbus.app.integrity rule: checks the main and the evaluation planes
    main = IntegrityPlane(FakeRegistry([row("a1")]), FakeObjects({"m.json", "o.md"}))
    evaluation = IntegrityPlane(FakeRegistry([row("e1", manifest_key="")]), FakeObjects(set()))
    report = AssetIntegrityChecker({"main": main, "evaluation": evaluation}).run()
    assert report.assets_checked == 2
    assert problems(report) == [("evaluation", "e1", INTERRUPTED)]


def test_integrity_storage_failure_reports_not_checked():
    # nimbus.app.integrity failure: a data service error gives "not checked" with the error
    planes = {"main": IntegrityPlane(FakeRegistry([], error=ConnectionError("postgres down")), FakeObjects(set()))}
    report = AssetIntegrityChecker(planes).run()
    assert report.status == "not_checked"
    assert "postgres down" in report.error, report.error


def test_integrity_issues_for_one_asset_are_listed_by_problem():
    # nimbus.app.integrity.report: the asset list shows each asset's problems
    integrity, _ = checker([row("a1"), row("a2", "m2.json", "o2.md")], {"o.md", "m2.json", "o2.md"})
    integrity.run()
    assert integrity.report.problems_for("main", "a1") == [MANIFEST_MISSING]
    assert integrity.report.problems_for("main", "a2") == []


def test_integrity_writes_one_log_record_per_run():
    # nimbus.app.integrity.report: writes one log record
    records: list[tuple] = []
    integrity, _ = checker([row("a1")], {"o.md"}, log=lambda *args, **kwargs: records.append((args, kwargs)))
    integrity.run()
    assert len(records) == 1, records
    assert records[0][1]["context"]["issues"] == 1


def test_integrity_background_start_runs_the_check_once():
    # nimbus.app.integrity rule: runs once after each start, in the background
    integrity, _ = checker([row("a1")], {"m.json", "o.md"})
    integrity.start().join(timeout=5)
    assert integrity.report.status == "complete"


class FakeMinio:
    """Stands in for the MinIO client. Keys in `errors` fail with that S3 error code."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors

    def _fail(self, key: str) -> None:
        if key in self.errors:
            raise S3Error(None, self.errors[key], "failed", key, "r", "h")  # type: ignore[arg-type]

    def stat_object(self, bucket: str, key: str):
        self._fail(key)
        return SimpleNamespace(content_type="text/plain")

    def get_object(self, bucket: str, key: str):
        self._fail(key)
        raise AssertionError("not reached in these tests")


def file_store(errors: dict[str, str]) -> FileStore:
    services = SimpleNamespace(
        minio_bucket="bucket",
        ensure_bucket=lambda: None,
        minio=lambda: FakeMinio(errors),
        record_database_interaction=lambda *args, **kwargs: None,
    )
    return FileStore(services)  # type: ignore[arg-type]


def test_file_store_exists_is_false_for_a_missing_key():
    # storage.FileStore.exists: NoSuchKey -> False
    assert file_store({"gone": "NoSuchKey"}).exists("gone") is False
    assert file_store({}).exists("here") is True


def test_file_store_exists_raises_other_storage_errors():
    # storage.FileStore.exists: any other error is not hidden as "missing"
    with pytest.raises(S3Error):
        file_store({"key": "AccessDenied"}).exists("key")


def test_file_store_get_raises_object_not_found_for_a_missing_key():
    # storage.FileStore.get: NoSuchKey -> ObjectNotFound with the key
    with pytest.raises(ObjectNotFound, match="gone"):
        file_store({"gone": "NoSuchKey"}).get("gone")


def test_integrity_hands_a_complete_report_to_on_report_and_survives_its_error():
    # Issue 1: the check stays read-only; a caller acts on the report, and its failure is logged, not raised
    seen, logs = [], []
    planes = {"main": IntegrityPlane(FakeRegistry([row("a1")]), FakeObjects({"o.md"}))}
    report = AssetIntegrityChecker(planes, on_report=seen.append).run()
    assert seen == [report] and problems(report) == [("main", "a1", MANIFEST_MISSING)]

    def broken(_report):
        raise RuntimeError("queue down")

    failing = AssetIntegrityChecker(planes, log=lambda *args, **kwargs: logs.append(args), on_report=broken).run()
    assert failing.status == "complete" and any(entry[2] == "report_handler_failed" for entry in logs)


def test_integrity_recheck_without_notify_never_repairs_again():
    seen = []
    planes = {"main": IntegrityPlane(FakeRegistry([row("a1")]), FakeObjects({"o.md"}))}
    report = AssetIntegrityChecker(planes, on_report=seen.append).run(notify=False)
    assert seen == [] and problems(report) == [("main", "a1", MANIFEST_MISSING)]
