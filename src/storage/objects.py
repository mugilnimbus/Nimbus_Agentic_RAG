import io
import time
import uuid

from minio.error import S3Error

from storage.connections import DataServices

MISSING_OBJECT_CODES = frozenset({"NoSuchKey", "NoSuchObject", "NotFound"})


class ObjectNotFound(LookupError):
    """The requested object key does not exist in the bucket."""

    def __init__(self, bucket: str, key: str) -> None:
        super().__init__(f"Object {key!r} does not exist in bucket {bucket!r}.")
        self.bucket = bucket
        self.key = key


class FileStore:
    """Original uploaded files stored as objects in MinIO."""

    def __init__(self, services: DataServices) -> None:
        self.services = services
        self.bucket = services.minio_bucket
        services.ensure_bucket()

    def put(self, data: bytes, filename: str, content_type: str | None) -> str:
        safe_name = (filename or "file").replace("/", "_").replace("\\", "_")
        key = f"uploads/{uuid.uuid4().hex}-{safe_name}"
        self._measure(
            "put_object",
            {"bucket": self.bucket, "object_key": key, "bytes": len(data)},
            lambda: self.services.minio().put_object(
                self.bucket,
                key,
                io.BytesIO(data),
                length=len(data),
                content_type=content_type or "application/octet-stream",
            ),
        )
        return key

    def put_at(self, key: str, data: bytes, content_type: str | None = None) -> str:
        """Idempotently write a well-known object such as a canonical manifest."""
        clean = str(key or "").strip().lstrip("/")
        if not clean or ".." in clean.split("/"):
            raise ValueError("Invalid object key.")
        self._measure(
            "put_object",
            {"bucket": self.bucket, "object_key": clean, "bytes": len(data)},
            lambda: self.services.minio().put_object(
                self.bucket,
                clean,
                io.BytesIO(data),
                length=len(data),
                content_type=content_type or "application/octet-stream",
            ),
        )
        return clean

    def exists(self, key: str) -> bool:
        """Return whether the object exists, without reading its content."""
        def operation() -> bool:
            try:
                self.services.minio().stat_object(self.bucket, key)
            except S3Error as error:
                if error.code in MISSING_OBJECT_CODES:
                    return False
                raise
            return True

        return self._measure("stat_object", {"bucket": self.bucket, "object_key": key}, operation)

    def get(self, key: str) -> tuple[bytes, str]:
        def operation():
            client = self.services.minio()
            try:
                response = client.get_object(self.bucket, key)
            except S3Error as error:
                if error.code in MISSING_OBJECT_CODES:
                    raise ObjectNotFound(self.bucket, key) from error
                raise
            try:
                data = response.read()
            finally:
                response.close()
                response.release_conn()
            try:
                content_type = client.stat_object(self.bucket, key).content_type
            except Exception:
                content_type = "application/octet-stream"
            return data, (content_type or "application/octet-stream")

        return self._measure(
            "get_object",
            {"bucket": self.bucket, "object_key": key},
            operation,
        )

    def delete(self, key: str) -> None:
        try:
            self._measure(
                "remove_object",
                {"bucket": self.bucket, "object_key": key},
                lambda: self.services.minio().remove_object(self.bucket, key),
            )
        except Exception:
            pass

    def clear(self) -> int:
        """Remove every object from this store's bucket without deleting the bucket."""
        def operation():
            client = self.services.minio()
            keys = [
                item.object_name
                for item in client.list_objects(self.bucket, recursive=True)
            ]
            for key in keys:
                client.remove_object(self.bucket, key)
            return len(keys)

        return self._measure("clear_bucket", {"bucket": self.bucket}, operation)

    def _measure(self, operation: str, context: dict, callback):
        started = time.perf_counter()
        status = "success"
        try:
            return callback()
        except Exception:
            status = "error"
            raise
        finally:
            self.services.record_database_interaction(
                "minio",
                operation,
                (time.perf_counter() - started) * 1000,
                status,
                context,
                source_component="file_store",
            )
