import base64
import hashlib
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from .config import WorkerSettings


class UploadError(RuntimeError):
    def __init__(self, message: str, *, retry: bool) -> None:
        super().__init__(message)
        self.retry = retry


class S3Store:
    def __init__(self, settings: WorkerSettings) -> None:
        self.bucket = settings.bucket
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
                raise UploadError("S3 rejected audio upload", retry=status >= 500 or status in {408, 409, 429}) from None
        if response.get("ChecksumSHA256") != checksum:
            raise UploadError("S3 checksum response did not match the audio", retry=False)

    def close(self) -> None:
        self.client.close()
