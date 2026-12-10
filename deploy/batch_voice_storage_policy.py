"""Print the additional S3 policy for a batch worker that enrolls voices."""

import argparse
import json
import re


def policy(bucket, prefix):
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket):
        raise ValueError("Expected an S3 bucket name")
    if not re.fullmatch(r"[-_a-zA-Z0-9]+(?:/[-_a-zA-Z0-9]+)*", prefix):
        raise ValueError("Expected a dedicated voice storage prefix")
    root = f"{prefix}/*/clone-*"
    references = f"{root}/upload/*/reference"
    profiles = [f"{root}/revisions/*/attempts/*/{file}" for file in ("profile.npz", "manifest.json")]
    resources = [f"arn:aws:s3:::{bucket}/{path}" for path in [references, *profiles]]
    return {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:GetObjectVersion", "s3:DeleteObject",
                                       "s3:DeleteObjectVersion"], "Resource": resources},
        {"Effect": "Allow", "Action": "s3:PutObject", "Resource": resources[1:]},
        {"Effect": "Allow", "Action": "s3:ListBucketVersions", "Resource": f"arn:aws:s3:::{bucket}",
         "Condition": {"StringLike": {"s3:prefix": [references, *profiles]}}},
    ]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--voice-prefix", required=True)
    args = parser.parse_args()
    print(json.dumps(policy(args.bucket, args.voice_prefix), indent=2))
