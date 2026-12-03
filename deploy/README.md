# Deploy the dispatcher and Redis

Use separate Compose projects, Redis namespaces, loopback HTTP ports and S3 prefixes for staging and production. Use an existing HTTPS reverse proxy. The dispatcher does not expose its container HTTP port to the public network. Redis publishes a TLS-only port on loopback by default. Bind it to a reachable interface only when worker network access has been arranged.

## Initialize an environment

Check port availability and certificate names. Supply the Redis leaf certificate with intermediates, its key, and the CA bundle used to verify it. Use a trusted public chain for production. Use a private staging CA only if every client trusts that specific CA and verifies the Redis identity.

```bash
sudo python3 deploy/init_runtime.py /etc/tts/staging \
  --project tts-staging --namespace tts:staging \
  --redis-hostname redis.staging.tts.internal \
  --redis-worker-host redis.staging.example.com \
  --tls-fullchain /path/to/fullchain.pem --tls-key /path/to/privkey.pem \
  --tls-ca /etc/ssl/certs/ca-certificates.crt \
  --bucket private-tts-bucket --region ap-southeast-1 \
  --audio-prefix tts/staging/audio
```

Both Redis names in the example need to be on the certificate. The external name defaults to the internal name. An external IP can be used with an IP SAN. For outbound Colab connections, arrange ACL/TLS access to the published `--redis-port` and use `--redis-bind` to select the host address that accepts them. Keep the generated runtime directory and cert private key restricted to the host. Reuse the same runtime directory when changing application images. The initializer refuses to replace an existing environment.

`dispatcher.env` uses the AWS default credential chain and virtual-hosted S3 addressing. An EC2 role needs `s3:GetObject` on the audio prefix. Verify instance role discovery from inside the running dispatcher. The worker identity requires `s3:PutObject` on its audio prefix. Configure Colab Secrets with the generated worker `REDIS_URL`, `S3_BUCKET`, and scoped AWS credentials including `AWS_SESSION_TOKEN` when using STS. Match `REDIS_NAMESPACE`, `S3_REGION` and `S3_AUDIO_PREFIX` to `worker.env`. When using a private staging CA, supply that CA as a file in the notebook runtime and add its absolute path as `ssl_ca_certs` in the Redis URL query. Keep hostname verification enabled. Set a unique `WORKER_ID` per replica.

Use a private bucket with Block Public Access, Bucket Owner Enforced, SSE-S3 and a bucket policy denying insecure transport. For `tts/staging/audio/`, try 9-day expiration with the default 7-day Redis mapping TTL and 5-minute signed URL TTL. This expiration also removes objects left after an upload before a Redis commit. Configure CORS for browser playback only after verifying the game origin and redirect origin behavior.

## Build and start

Record a unique `TTS_DISPATCHER_IMAGE` tag in `compose.env` before building a release. Preserve the prior image and its configuration to permit rollback.

```bash
sudo docker compose --env-file /etc/tts/staging/compose.env config --quiet
sudo docker compose --env-file /etc/tts/staging/compose.env build
sudo docker compose --env-file /etc/tts/staging/compose.env up -d --wait
sudo docker compose --env-file /etc/tts/staging/compose.env ps
curl -fsS http://127.0.0.1:18080/health/live
curl -fsS http://127.0.0.1:18080/health/ready
```

The readiness response gives Redis health plus `workers_available`. A ready dispatcher can serve cached items with zero workers. Include `nginx-tts-location.conf` in an existing HTTPS server block and set `large_client_header_buffers 4 32k;` on that virtual host so the application can enforce its own 24 KiB query limit. Use the proper loopback port for that environment. Forward the originating request's bearer token or inject the dispatcher bearer only from an authenticated, trusted same-origin gateway. Validate the proxy config before reloading it. Preserve the `302`, `Location`, and `Cache-Control` fields. Omit query strings and signed locations from all ingress logs.

For standalone staging HTTPS, `gateway.compose.yml` uses `nginx-staging.conf` in a separate Compose project and joins the staging network by name. Set `TTS_GATEWAY_NETWORK`, `TTS_GATEWAY_PORT`, and `TTS_GATEWAY_CERT_DIR` in a separate Compose environment file. The certificate directory contains `server.fullchain.pem` and `server.key` readable by container UID 101. The HTTPS port only forwards `/health/live`, `/health/ready` and `/api/tts`. Clients must trust the staging HTTPS CA, which can differ from the Redis CA.

```bash
sudo docker compose --env-file /etc/tts/staging-https/gateway.env \
  -f deploy/gateway.compose.yml up -d --wait
curl --cacert /path/to/staging-https-ca.pem -fsS https://staging-host:10444/health/live
```

## Backup and rollback

During a maintenance window, stop Colab claims and let active work drain before running the backup command. It stops the two Compose services, archives the Redis volume, verifies the archive is readable, and restarts the services. Use root-only encrypted storage for backups because pending jobs may include TTS text.

```bash
sudo bash deploy/backup_redis.sh /etc/tts/staging/compose.env /var/backups/tts-staging
```

To roll back an application change that is compatible with the stored Redis schema, restore the prior `TTS_DISPATCHER_IMAGE` in `compose.env` and run `docker compose --env-file /etc/tts/staging/compose.env up -d --no-build --no-deps --wait dispatcher` with `sudo`. Restore compatible worker source as needed. Verify readiness and use a known cached cue followed by a new cue. For incompatible Redis schema changes, restore into a separate volume with the matching release and verify before cutover. Retain the live volume and S3 objects. Redis uses AOF `everysec`, which can lose roughly one second of writes on an abrupt host failure.

## Benchmark the CPU ONNX worker

Use a separate dispatcher and Redis namespace per backend. The CPU profile needs an S3 object prefix ending in `/audio/cpu`. Give the CPU dispatcher and workers the same `REDIS_NAMESPACE` ending in `:cpu`, `VOICE_PROFILE_VERSION=vi-presets-onnx-fp32-v1`, and `VIENEU_CODEC_REVISION=ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae`. Keep the other model revisions aligned with the CUDA worker. Configure scoped Redis and S3 credentials, then prepare the pinned ONNX assets before starting the CPU worker.

```bash
python -m pip install -r worker/requirements-onnx.txt
export VIENEU_DEVICE=cpu
export VIENEU_ONNX_THREADS=2
export VIENEU_ONNX_CACHE=/path/to/dedicated/onnx-cache
export REDIS_NAMESPACE=tts:staging:cpu
export S3_AUDIO_PREFIX=tts/staging/audio/cpu
export VOICE_PROFILE_VERSION=vi-presets-onnx-fp32-v1
export VIENEU_CODEC_REVISION=ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae
python -m worker.onnx_assets
python -m worker
```

The model child uses this cache offline, checks the codec snapshot revision, and runs ONNX Runtime with the CPU execution provider. FFmpeg and ffprobe are still required on the worker. Run `tests/deployment_acceptance.py benchmark` with the same run ID against the two isolated dispatcher endpoints to hold prompt text and request options constant.
