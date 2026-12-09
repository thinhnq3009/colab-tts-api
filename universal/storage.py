import base64
import hashlib
import io
import json
import logging
import time
from pathlib import Path

from .config import MAX_BYTES
from .queue import encode

LOG = logging.getLogger(__name__)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class IntegrityError(ValueError):
    pass


class Storage:
    def __init__(self, client, bucket):
        self.client = client
        self.bucket = bucket

    def pull(self, ref, path):
        started = time.monotonic()
        version = ref.get("version")
        pin = {"VersionId": version} if version and version != "null" else {}
        if ref.get("etag"):
            pin["IfMatch"] = ref["etag"]
        response = self.client.get_object(Bucket=self.bucket, Key=ref["key"], **pin)
        try:
            size = ref["size"]
            if not 0 < size <= MAX_BYTES or response["ContentLength"] != size:
                raise IntegrityError("artifact_size")
            sha = hashlib.sha256()
            remaining = size
            with path.open("wb") as output:
                while remaining:
                    block = response["Body"].read(min(remaining, 1024 * 1024))
                    if not block:
                        raise IntegrityError("artifact_truncated")
                    sha.update(block)
                    output.write(block)
                    remaining -= len(block)
            if sha.hexdigest() != ref["sha256"]:
                raise IntegrityError("artifact_checksum")
        finally:
            response["Body"].close()
        LOG.info("s3_download seconds=%.3f bytes=%d", time.monotonic() - started, size)
        return path

    def push(self, claim, path, name, mime):
        job, kind, token = claim.identity
        key = f"uai/v1/{claim.job['tenant']}/jobs/{job}/{kind}/{token}/{name}"
        size = path.stat().st_size
        if not 0 < size <= MAX_BYTES:
            raise IntegrityError("artifact_size")
        sha = digest(path)
        with path.open("rb") as body:
            return self._put(body, key, size, sha, mime)

    def put_input(self, key, payload, sha):
        return self._put(io.BytesIO(payload), key, len(payload), sha, "text/plain; charset=utf-8",
                         reuse=True)

    def _put(self, body, key, size, sha, mime, *, reuse=False):
        from botocore.exceptions import ClientError

        started = time.monotonic()
        encoded = base64.b64encode(bytes.fromhex(sha)).decode("ascii")
        try:
            uploaded = self.client.put_object(
                Bucket=self.bucket, Key=key, Body=body, ContentLength=size, ContentType=mime,
                ChecksumAlgorithm="SHA256", ChecksumSHA256=encoded, IfNoneMatch="*", ServerSideEncryption="AES256",
            )
        except ClientError as error:
            if not reuse or error.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                raise
            uploaded = {}
        version = uploaded.get("VersionId")
        pinned = {"VersionId": version} if version and version != "null" else {}
        head = self.client.head_object(Bucket=self.bucket, Key=key, ChecksumMode="ENABLED", **pinned)
        if head["ContentLength"] != size or head.get("ChecksumSHA256") != encoded or not head.get("ETag"):
            raise IntegrityError("uploaded_artifact_integrity")
        LOG.info("s3_upload seconds=%.3f bytes=%d", time.monotonic() - started, size)
        return {"key": key, "size": size, "sha256": sha, "etag": head["ETag"], "version": version}

    def json(self, ref, directory):
        path = Path(directory) / "read.json"
        self.pull(ref, path)
        return json.loads(path.read_text(encoding="utf-8"))

    def push_json(self, claim, directory, name, data):
        path = Path(directory) / "write.json"
        path.write_text(encode(data), encoding="utf-8")
        return self.push(claim, path, name + ".json", "application/json")
