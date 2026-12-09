import asyncio
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from .config import Settings


class SigningUnavailable(Exception):
    pass


class S3Signer:
    def __init__(self, settings: Settings, *, metadata: bool = False, credentials: dict | None = None):
        if not settings.bucket:
            raise ValueError("S3_BUCKET is required")
        self.settings = settings
        limits = {"connect_timeout": 1, "read_timeout": 2, "retries": {"total_max_attempts": 1}} if metadata else {}
        self.client = boto3.session.Session().client(
            "s3",
            region_name=settings.region,
            endpoint_url=settings.endpoint,
            config=Config(signature_version="s3v4", s3={"addressing_style": settings.s3_addressing_style}, **limits),
            **(credentials or {}),
        )
        self.executor = ThreadPoolExecutor(max_workers=settings.signing_concurrency, thread_name_prefix="s3-sign")
        self.capacity = asyncio.Semaphore(settings.signing_concurrency)

    def _sign(self, object_key: str) -> str:
        try:
            return self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.settings.bucket, "Key": object_key},
                ExpiresIn=self.settings.signed_url_seconds,
            )
        except (BotoCoreError, ClientError):
            raise SigningUnavailable() from None

    async def _run(self, operation, *args):
        await self.capacity.acquire()
        try:
            future = asyncio.get_running_loop().run_in_executor(self.executor, operation, *args)
        except Exception:
            self.capacity.release()
            raise

        def release(operation: asyncio.Future) -> None:
            self.capacity.release()
            if not operation.cancelled():
                operation.exception()

        future.add_done_callback(release)
        # Credential refresh can outlive the HTTP deadline. Keep its capacity
        # reserved until the underlying operation exits.
        return await asyncio.shield(future)

    async def __call__(self, object_key: str) -> str:
        return await self._run(self._sign, object_key)

    async def close(self) -> None:
        await asyncio.to_thread(self.executor.shutdown, cancel_futures=True)
        self.client.close()
