"""Issue bounded reference upload forms and inspect S3 object metadata only."""

from botocore.exceptions import BotoCoreError, ClientError

from .signing import S3Signer, SigningUnavailable


class ReferenceMissing(Exception):
    pass


class ReferenceMismatch(Exception):
    pass


class VoiceStorage:
    def __init__(self, s3: S3Signer):
        self.s3 = s3

    def _presigned_upload(self, key: str, content_type: str, size: int, ttl: int) -> dict:
        try:
            return self.s3.client.generate_presigned_post(
                Bucket=self.s3.settings.bucket,
                Key=key,
                Fields={"Content-Type": content_type},
                Conditions=[{"Content-Type": content_type}, ["content-length-range", size, size]],
                ExpiresIn=ttl,
            )
        except (BotoCoreError, ClientError):
            raise SigningUnavailable() from None

    async def presigned_upload(self, key: str, content_type: str, size: int, ttl: int) -> dict:
        return await self.s3._run(self._presigned_upload, key, content_type, size, ttl)

    def _head_reference(self, key: str, size: int, content_type: str) -> tuple[str, str]:
        try:
            info = self.s3.client.head_object(Bucket=self.s3.settings.bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                raise ReferenceMissing() from None
            raise SigningUnavailable() from None
        except BotoCoreError:
            raise SigningUnavailable() from None
        if info["ContentLength"] != size or info.get("ContentType", "").lower() != content_type:
            raise ReferenceMismatch()
        version = info.get("VersionId") or ""
        etag = info.get("ETag") or ""
        if version == "null":
            version = ""
        if not version and not etag:
            raise ReferenceMismatch()
        return version, etag

    async def head_reference(self, key: str, size: int, content_type: str) -> tuple[str, str]:
        return await self.s3._run(self._head_reference, key, size, content_type)
