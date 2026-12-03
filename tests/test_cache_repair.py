from unittest.mock import Mock
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from botocore.exceptions import ClientError
from redis import Redis

from dispatcher.repair_cache import repair


def test_repair_works_with_scoped_script_acl_and_preserves_newer_mapping(redis_url):
    namespace = f"repair-{uuid4().hex}"
    cache_key = f"{namespace}:cache:digest"
    stale = "tts/staging/audio/digest/stale.mp3"
    replacement = "tts/staging/audio/digest/replacement.mp3"
    missing = ClientError({"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}}, "HeadObject")
    denied = ClientError({"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "HeadObject")

    with Redis.from_url(redis_url, decode_responses=True) as admin:
        admin.execute_command(
            "ACL", "SETUSER", namespace, "on", ">test-password", f"~{namespace}:*",
            "+get", "+set", "+del", "+evalsha", "+script|load",
        )
    with Redis(host="127.0.0.1", port=urlsplit(redis_url).port, username=namespace,
               password="test-password", decode_responses=True) as redis:
        redis.set(cache_key, stale)
        storage = Mock()
        storage.head_object.side_effect = denied
        with pytest.raises(ClientError, match="AccessDenied"):
            repair(redis, storage, namespace, "test-bucket", "digest", stale)
        assert redis.get(cache_key) == stale

        def commit_replacement(**_):
            redis.set(cache_key, replacement)
            raise missing

        storage.head_object.side_effect = commit_replacement
        assert repair(redis, storage, namespace, "test-bucket", "digest", stale) == "mapping_changed"
        assert redis.get(cache_key) == replacement

        storage.head_object.side_effect = missing
        assert repair(redis, storage, namespace, "test-bucket", "digest", replacement) == "mapping_removed"
        assert redis.get(cache_key) is None
