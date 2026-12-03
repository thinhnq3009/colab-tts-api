"""Invalidate one confirmed missing S3 object without disturbing newer results."""

import argparse
import re

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from redis import Redis

from dispatcher.config import Settings


COMPARE_DELETE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


def repair(redis, s3, namespace, bucket, digest, expected_key):
    mapping = f"{namespace}:cache:{digest}"
    if redis.get(mapping) != expected_key:
        return "mapping_changed"
    try:
        s3.head_object(Bucket=bucket, Key=expected_key)
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            # S3 deliberately hides missing keys from roles lacking ListBucket.
            # Only an identity that can distinguish missing from denied may repair.
            raise
    else:
        return "object_present"
    removed = redis.register_script(COMPARE_DELETE)(keys=[mapping], args=[expected_key])
    return "mapping_removed" if removed else "mapping_changed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("digest")
    parser.add_argument("object_key")
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{64}", args.digest):
        parser.error("Expected a SHA-256 cache digest")
    if not re.fullmatch(r"[A-Za-z0-9/_-]+/" + args.digest + r"/[a-f0-9]{32}\.mp3", args.object_key):
        parser.error("Object key must match the specified digest and attempt path")
    settings = Settings.from_env()
    s3 = boto3.client("s3", region_name=settings.region, endpoint_url=settings.endpoint,
                      config=Config(connect_timeout=2, read_timeout=2, retries={"total_max_attempts": 1}))
    try:
        with Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=2,
                            socket_connect_timeout=2) as redis:
            print(repair(redis, s3, settings.namespace, settings.bucket, args.digest, args.object_key))
    except ClientError as error:
        parser.exit(1, f"S3 HEAD returned {error.response['ResponseMetadata']['HTTPStatusCode']}; mapping retained\n")
    finally:
        s3.close()


if __name__ == "__main__":
    main()
