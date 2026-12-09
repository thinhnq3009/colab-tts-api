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

For standalone staging HTTPS, `gateway.compose.yml` uses `nginx-staging.conf` in a separate Compose project and joins the staging network by name. Set `TTS_GATEWAY_NETWORK`, `TTS_GATEWAY_PORT`, and `TTS_GATEWAY_CERT_DIR` in a separate Compose environment file. The certificate directory contains `server.fullchain.pem` and `server.key` readable by container UID 101. The HTTPS port forwards `/health/live`, `/health/ready`, `/api/tts`, `/api/tts/voices`, `/docs`, and `/openapi.json`. Use **Authorize** in Swagger UI to supply the dispatcher bearer token for playback. Clients must trust the staging HTTPS CA, which can differ from the Redis CA.

The standalone staging gateway also forwards the Universal Worker video API routes. Enable them on the dispatcher with `UAI_VIDEO_ENABLED=1` after configuring the staging Redis and S3 permissions in [the Universal Worker guide](../universal/README.md). The gateway limits video API JSON bodies to 16 KiB. Media uploads go directly to S3 using signed requests.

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

## Voice cloning

Use one private S3 prefix per deployment, for example `TTS_VOICE_STORAGE_PREFIX=tts/staging/voices`, separate from the MP3 lifecycle prefix. Set the same value on dispatcher and workers. Use TLS, Block Public Access and server-side encryption. Treat recordings, profiles, manifests, Redis backups and listening samples as sensitive. Keep credentials, signed fields, text and recordings out of logs and notebook outputs.

| Principal | S3 scope |
| --- | --- |
| Dispatcher | Sign playback GET within the audio prefix. Authorize `s3:PutObject` (direct POST) and `s3:GetObject` (HEAD) for `<voice-prefix>/<tenant>/clone-*/upload/*/reference`. S3 may return 403 for a missing key when ListBucket is unavailable. |
| Enrollment worker | GetObject and GetObjectVersion for reference keys, PutObject under the corresponding `revisions/*/attempts/*/` paths. Attempt writes use conditional creation and SHA-256. |
| Playback worker | GetObject on `profile.npz` and `manifest.json` within permitted revision prefixes, PutObject on its existing audio prefix. |
| Cleanup worker | ListBucketVersions restricted by voice prefix, DeleteObject and DeleteObjectVersion scoped to reference and attempt objects. AES256 (SSE-S3) is used for profile writes. |

Short-lived credentials issued for the old audio-only worker need the matching role permissions before enabling a capability. For browser uploads, authorize POST from the specific admin origin in the bucket CORS policy. The client's upload request includes S3 form fields and the file. The admin bearer belongs on dispatcher requests only. The staging Nginx route limits management bodies to 16 KiB and forwards the idempotency key. Existing gateway rules that inject a general playback token must forward the authenticated admin credential on management paths separately.

1. Keep `TTS_VOICE_CLONE_ENABLED=false` while installing the updated dispatcher and workers. Apply the namespace-scoped commands and channel permissions from `init_runtime.redis_acl` to existing users with their existing password hashes. Back up the registry and test in a staging namespace. Preserve the existing model, SDK, codec and FFmpeg profile settings.
2. Start a dedicated CUDA worker with `TTS_WORKER_ENABLE_ENROLLMENT=true` and a separate live CUDA replica with `TTS_WORKER_ENABLE_CLONE_PLAYBACK=true`. Enrollment on a live replica also requires `TTS_WORKER_ALLOW_SHARED_ENROLLMENT=true` and can delay playback. Enable `TTS_WORKER_ENABLE_VOICE_CLEANUP=true` on a worker with deletion rights. Clone-capable workers must agree on the model and profile compatibility hash. Older workers and CPU ONNX workers continue to consume preset jobs.
3. Configure the default tenant with `TTS_VOICE_TENANT`, `TTS_API_KEY` and a distinct `TTS_VOICE_CLONE_ADMIN_SECRET`. For additional tenants use `TTS_VOICE_TENANT_KEYS`, a secret JSON object mapping each tenant ID to separate `playback` and `admin` bearers. Keep tokens unique. Enable the dispatcher flag. Test the same authorized reference with each denoise setting, save a pair of listening samples, compare the reference voice and Vietnamese pronunciation. Use a new private output directory per run.

   ```sh
   python tests/staging_clone_acceptance.py --base-url "$STAGING_URL" \
     --reference "$AUTHORIZED_WAV" --consent-confirmed --output-dir "$NEW_PRIVATE_DIR"
   ```

4. For replica acceptance, enroll on A, synthesize unique text on B, then restart A in playback mode and synthesize new text with B offline after the reference has been collected. Warm the expected live profiles on every playback replica with `TTS_VOICE_PROFILE_PREWARM`. With both GPUs offline, replay the cached cue and verify 302/HIT and Range 206. Keep the default 5-second playback deadline during testing.
5. Collect worker logs from each replica. While exercising enrollment and live playback, sample GPU memory and utilization in the runtime and stop sampling after the run. Summarize phase counts, cold/warm profile latency, cache hits, retries and failures with the following commands. The staging probe reports end-to-end audio cache miss/hit latency separately.

   ```sh
   nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -l 1 > gpu.csv
   python verification/clone_metrics.py enrollment.log playback.log --gpu-csv gpu.csv
   ```

**Deletion and retention.** DELETE immediately removes the READY index entry and leaves an audit tombstone. A worker with cleanup enabled consumes durable deletion tasks. It removes reference versions after the upload window and grace period so a still-valid POST cannot recreate a retained recording. It removes losing attempt files after the job deadline and grace period, and committed profile/manifest versions after a tombstone. Monitor cleanup backlog and failures. Configure lifecycle expiry for playback MP3s including noncurrent versions according to the existing audio retention policy. These objects use the audio lifecycle, so already issued signed URLs can continue to work for their remaining TTL (default 300 seconds). Preserve READY profiles throughout the voice's active lifetime.

**Restore and reconciliation.** Restore a consistent Redis AOF/volume backup into an isolated namespace or deployment before enabling traffic or GC. Cross-check each READY record's tenant, ID, revision, compatibility, profile checksum and exact attempt keys against its private S3 manifest and typed profile. Reconcile backup age with subsequent tombstones and pending cleanup before restoring access. Keep orphan attempts quarantined until a trusted registry or deletion journal establishes their status. An S3 manifest alone cannot establish current authorization or undo deletion. Roll back through the updated dispatcher with cloning disabled so reserved clone slugs still fail explicitly. Keep registry data and bucket objects while restoring preset playback.

To repeat the isolated Colab acceptance without changing deployed services, start disposable Redis and S3-compatible processes bound to loopback on the GPU host. In the pinned model environment install the dispatcher requirements and httpx from the test requirements. Supply the fixture credentials in the environment, an existing private fixture bucket and explicit loopback ports in `REDIS_URL` and `S3_ENDPOINT_URL`. Run from the checkout root.

```sh
PYTHONPATH=. python tests/cuda_clone_stack.py --reference "$AUTHORIZED_WAV" \
  --consent-confirmed --output-dir "$NEW_PRIVATE_DIR"
```

The runner creates a new namespace and object prefixes, starts independent model processes, verifies profile reuse across restart, tests offline hits and deletion, then writes `report.json`, listening samples, the worker log and GPU readings. Stop the disposable services after collecting the results.
