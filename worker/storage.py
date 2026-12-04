import base64
import hashlib
import re
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from shared.voices import CLONE_ID, TENANT_ID

from .config import WorkerSettings
from .enrollment import EnrollmentError


class UploadError(RuntimeError):
    def __init__(self, message: str, *, retry: bool) -> None:
        super().__init__(message)
        self.retry = retry


class S3Store:
    def __init__(self, settings: WorkerSettings) -> None:
        self.bucket = settings.bucket
        self._voice_prefix = f"{re.escape(settings.voice_storage_prefix)}/{TENANT_ID.pattern}/{CLONE_ID.pattern}"
        self.client = boto3.client(
            "s3", region_name=settings.region, endpoint_url=settings.s3_endpoint,
            config=Config(
                signature_version="s3v4", connect_timeout=settings.s3_connect_timeout_ms / 1_000,
                read_timeout=settings.s3_read_timeout_ms / 1_000,
                retries={"total_max_attempts": 1},
                s3={"addressing_style": "path"} if settings.s3_endpoint else None,
                max_pool_connections=settings.concurrency,
            ),
        )

    def put(self, path: Path, key: str) -> None:
        with path.open("rb") as body:
            checksum = base64.b64encode(hashlib.file_digest(body, "sha256").digest()).decode("ascii")
            body.seek(0)
            try:
                response = self.client.put_object(
                    Bucket=self.bucket, Key=key, Body=body, ContentLength=path.stat().st_size,
                    ContentType="audio/mpeg", IfNoneMatch="*", ChecksumSHA256=checksum,
                )
            except ClientError as error:
                status = error.response["ResponseMetadata"]["HTTPStatusCode"]
                raise UploadError("S3 rejected audio upload", retry=_retryable(status)) from None
        if response.get("ChecksumSHA256") != checksum:
            raise UploadError("S3 checksum response did not match the audio", retry=False)

    def _voice_key(self, key: str, *, reference: bool = False, profile: bool = False) -> None:
        upload = r"/upload/[0-9a-f]{32}/reference"
        artifact = r"/revisions/[1-9][0-9]*/attempts/[0-9a-f]{32}/(?:profile\.npz|manifest\.json)"
        suffix = upload if reference else artifact if profile else f"(?:{upload}|{artifact})"
        if not re.fullmatch(self._voice_prefix + suffix, key):
            raise ValueError("Invalid private voice object key")

    def _read_private(self, key: str, max_bytes: int, **pinned) -> tuple[bytes, dict]:
        result = self.client.get_object(Bucket=self.bucket, Key=key, **pinned)
        body = result["Body"]
        try:
            length = result["ContentLength"]
            if not 0 < length <= max_bytes:
                raise ValueError("Private voice object exceeds its size limit")
            data = body.read(max_bytes + 1)
            if len(data) != length:
                raise ValueError("Private voice object does not match its declared length")
            return data, result
        finally:
            body.close()

    def get_reference(self, record: dict[str, str], destination: Path, max_bytes: int) -> None:
        key = record["reference_key"]
        pinned = {}
        version = record.get("reference_version")
        if version and version != "null":
            pinned["VersionId"] = version
        elif etag := record.get("reference_etag"):
            pinned["IfMatch"] = etag
        else:
            raise EnrollmentError("reference_changed")
        try:
            self._voice_key(key, reference=True)
            data, response = self._read_private(key, min(max_bytes, int(record["size_bytes"])), **pinned)
            if response.get("ContentType", "").lower() != record["content_type"]:
                raise EnrollmentError("reference_invalid_type")
            if len(data) != int(record["size_bytes"]) or hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise EnrollmentError("reference_checksum_mismatch")
            destination.write_bytes(data)
        except EnrollmentError:
            raise
        except ValueError:
            raise EnrollmentError("reference_changed") from None
        except ClientError as error:
            status = error.response["ResponseMetadata"]["HTTPStatusCode"]
            if status in {404, 412}:
                raise EnrollmentError("reference_changed") from None
            raise EnrollmentError("reference_download_failed", retry=_retryable(status)) from None

    def get_private(self, key: str, max_bytes: int) -> bytes:
        self._voice_key(key, profile=True)
        try:
            body, _ = self._read_private(key, max_bytes)
            return body
        except ClientError as error:
            status = error.response["ResponseMetadata"]["HTTPStatusCode"]
            raise UploadError("Profile download failed", retry=_retryable(status)) from None

    def put_private(self, key: str, data: bytes, content_type: str) -> None:
        self._voice_key(key, profile=True)
        checksum = base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
        try:
            result = self.client.put_object(
                Bucket=self.bucket, Key=key, Body=data, ContentLength=len(data), ContentType=content_type,
                IfNoneMatch="*", ChecksumSHA256=checksum, ServerSideEncryption="AES256",
            )
        except ClientError as error:
            status = error.response["ResponseMetadata"]["HTTPStatusCode"]
            raise UploadError("Profile upload failed", retry=_retryable(status)) from None
        if result.get("ChecksumSHA256") != checksum:
            raise UploadError("Profile upload checksum did not match", retry=False)

    def delete_private(self, key: str, all_versions: bool) -> None:
        self._voice_key(key)
        if not all_versions:
            self.client.delete_object(Bucket=self.bucket, Key=key)
            return
        pages = self.client.get_paginator("list_object_versions").paginate(Bucket=self.bucket, Prefix=key)
        for page in pages:
            for version in (*page.get("Versions", []), *page.get("DeleteMarkers", [])):
                if version["Key"] == key:
                    self.client.delete_object(Bucket=self.bucket, Key=key, VersionId=version["VersionId"])

    def close(self) -> None:
        self.client.close()


def _retryable(status: int) -> bool:
    return status >= 500 or status in {408, 409, 429}
