# Universal AI Worker

Use [Universal_AI_Worker.ipynb](../notebooks/Universal_AI_Worker.ipynb) in Batch mode for OCR, STT, TTS and voice enrollment on CPU or one T4.

The notebook detects the device before installing dependencies. Choose CPU or T4 in Colab and use **Run all**. Select `universal-worker-session.json` in the first cell. Models are cached under `/content` and downloaded again on a new VM. Batch and Live use the existing session format. Each device has its own Python environments. Multiple Batch Colab runtimes can use the same valid session, Redis queue and S3 bucket. Each supervisor generates its own ID. Redis grants a lease to one worker per stage at a time. If a worker disconnects, another can resume eligible stages from saved checkpoints after lease expiry and retry backoff. Update the dispatcher first, then restart each notebook with matching model revisions.

On CPU, Batch runs one stage at a time with batch size 1. It unloads the previous engine and checks available RAM before loading another. The per-engine MiB budgets apply to RAM here. The notebook reserves 9 GiB for a cold STT start plus 1 GiB of system headroom to accommodate ASR and alignment together. CPU uses the pinned FP32 VieNeu ONNX export and MOSS ONNX codec, Qwen ASR and ForcedAligner in PyTorch FP32, and the same PP-OCRv5 Server weights. The voice profile format, model IDs, audio settings and OCR sampling stay unchanged. CPU and CUDA outputs can differ, especially for sampled speech. Long jobs can still hit their original API deadlines.

Set `RUN_SMOKE = True` for a Batch startup check of each enabled engine. Check `device` in `worker_metrics`. The benchmark section requires a T4.

## Huyền Review on Batch T4

Use `"voice": "huyen-review"` in `POST /v1/tts` or a dubbed video job. This selects the merged VieNeu v3 Turbo checkpoint 51 with its own Giọng Review embedding, temperature 0.75 and pitch 1.0. The default voice, Ngọc Huyền, cloned voices and Live remain unchanged.

1. Deploy the updated dispatcher. Include `huyen-review` when using an explicit `TTS_ENABLED_VOICES` list. The default wildcard includes it.
2. Restart all Batch TTS workers on the new code. Leave `ENABLE_HUYEN_REVIEW` enabled on at least one T4. Its session needs `s3:GetObject` for `tts/lora/review/20261224-0923/review-merged.zip` in the session bucket on first use. Alternatively, put the same ZIP in `/content/uai-downloads/huyen-review/`. The notebook checks SHA-256 before extracting on the local SSD. The model subprocess receives the local path without S3 credentials.
3. Check `GET /v1/voices`. The slug appears when a T4 advertises the pinned model and all TTS workers understand the routing flag. Older workers must drain before enabling this voice. CPU workers skip review synthesis. If the model is unavailable, new review requests return HTTP 422 and other voices remain usable.

## Staging setup

1. Use a new staging configuration with Redis 8 and private S3. For a new Linux Compose project, `deploy/init_runtime.py --enable-universal-video` generates an opt-in dispatcher config and a separate `video-worker.env`. The video account has write access to `uai:v1:*` and read access to the legacy voice registry. Existing playback and enrollment accounts keep their original ACLs. The video namespace is fixed, so a Redis instance should serve one Universal environment.
2. Use separate staging credentials. The dispatcher needs signed upload/get and metadata access under `uai/v1/`. The batch worker needs to read verified inputs, write and verify its attempt objects, and read profile NPZ and manifest objects for cloned voices. Versioned downloads need `s3:GetObjectVersion`. For the notebook connectivity check, grant access to a known staging object and set `UAI_S3_PROBE_KEY` to its key, or permit the bucket check. Configure storage lifecycle for staging results and orphan attempts with retention longer than the Redis job window plus active deadlines.
3. Set `UAI_VIDEO_ENABLED=1` on the staging dispatcher. For translation and dubbing set the same `UAI_TRANSLATION_MODEL` on the dispatcher and worker. On the worker set `UAI_TRANSLATION_URL` to the HTTPS OpenAI-compatible chat completions endpoint and supply its staging key. That endpoint receives source cue text when a job requests translation. Use the loopback dispatcher port for initial API tests. Current Nginx allowlists require an explicit staging route for `/v1/video/` if a proxy is in use.
4. Open the notebook from `master` on GitHub and upload the private Colab session JSON. The source cell resolves the current branch tip and checks out that commit each time it runs. Set `SOURCE_REF` to a full commit SHA to roll back. Use a GitHub token with Contents: Read in the session or Colab Secrets. The notebook infers Batch for the `video-worker` Redis account and Live for `worker`. Set `CREDENTIAL_SOURCE = "secrets"` to use Colab Secrets for the entire session.
5. T4 Batch defaults to `parallel` scheduling with `GPU_SLOTS = 3`. To upgrade an active Colab, drain it with section 13, reopen the notebook from GitHub and run it again. Enable the engine flags for the desired pipeline. Use T4 with a Linux Colab Python supported by the pinned wheels. The OCR environment uses PaddlePaddle GPU 3.2.2 cu126, PaddleOCR 3.4.1 and PaddleX 3.4.3. Qwen3-ASR 0.0.6 uses the Transformers 4.57.6 backend, SDPA and FP16. Qwen and VieNeu use PyTorch 2.8.0 cu128. Match the dispatcher model pins to [config.py](config.py) and [worker/config.py](../worker/config.py).

The session format works for Batch and Live with the corresponding Redis account and S3 permissions. Existing sessions use the same fields as the [session example](../deploy/worker-session.example.json). To issue a fresh Batch session on the staging host, supply a fresh STS response for the Batch role.

```bash
python3 deploy/export_colab_session.py /path/to/private/universal-worker-session.json \
  --mode batch --credentials /path/to/private/batch-sts.json
```

Use `--mode live` with the Live STS role. Pass `--github-token-file` to include a read-only token or keep the token in Colab Secrets. Save session JSON outside the repository.

## Video API

Use the asynchronous `POST /v1/tts` for batch playback. Poll the job and download the MP3 when the job succeeds. The legacy `GET /api/tts` uses the live playback queue.

| Method and path | Request |
| --- | --- |
| `GET /v1/health/ready` | List active Batch worker IDs in `workers` and read the combined readiness of OCR, STT, TTS and voice enrollment. A configured model can be cold before the first job. |
| `POST /v1/uploads` | Get a checksum-bound S3 PUT URL for an image, audio file or video. |
| `POST /v1/ocr` | Submit uploaded PNG/JPEG or video. `roi` defaults to the full image. |
| `POST /v1/stt` | Submit uploaded audio or video. Set `source_language` if known. |
| `POST /v1/tts` | Submit `text` of up to 1,500 characters and an optional preset or existing cloned `voice`. The result is MP3. |
| `GET /v1/jobs/{id}` | Get job status and a signed JSON or MP3 download. Append `/cancel` or `/retry` for the respective POST. |
| `GET /v1/voices` | List presets and the authenticated tenant's ready clones. |
| `POST /v1/voices/clone` | Create a voice record and get a private S3 upload form. Send a voice admin bearer and `Idempotency-Key` with the name, MIME type, byte size, SHA-256, denoise preference and consent confirmation. |
| `POST /v1/voices/{voice_id}/complete` | Verify the uploaded reference and queue enrollment. |
| `GET /v1/voices/{voice_id}` | Poll enrollment. When the voice is `ready`, pass its ID as `voice` in `POST /v1/tts`. |
| `DELETE /v1/voices/{voice_id}` | Tombstone the voice and schedule deletion of its reference and profile artifacts. |

Video OCR accepts `ocr_chunk_seconds` (default 20) on `POST /v1/ocr`. Transcript STT accepts `stt_chunk_seconds` (default 10) on `POST /v1/stt`. Both fields are available on `POST /v1/video/jobs`, for example `{"media": ..., "source_mode":"hybrid", "ocr_chunk_seconds":15, "stt_chunk_seconds":10}`. Use whole seconds from 1 to 30. OCR still samples at 5 fps. Image OCR does not use video checkpoints.

Poll `stages.ocr.chunk_seconds` and `stages.stt.chunk_seconds` for effective values. Existing jobs retain 2/8 seconds on resume. Drain old workers and update workers before enabling the updated dispatcher.

Use a tenant bearer token and send `Idempotency-Key` with job submissions. The `/v1/video/*` paths below remain available for video dubbing and hybrid processing.

### Standalone speech

Send one complete speech group as `{"text":"Xin chào anh.","voice":"ngoc-huyen"}` to `POST /v1/tts`. The worker keeps a single natural-speed MP3 and the existing `download` contract. With default VieNeu settings, 256 characters is a soft normalized chunk limit. The decoder also has a phoneme-dependent limit and a maximum of 300 frames (about 24 seconds per chunk). The worker checks the normalized chunks and waveform duration, splits at natural boundaries when necessary and rejoins them in order. A split adds `warnings=[{"code":"text_split","parts":2}]`. An unusable waveform or an unresolved decoder limit can fail with `incomplete_audio`. This heuristic cannot establish that every word was spoken. Check the last words with real preset and cloned voices before rollout. The standalone encoder allows up to 300 seconds and 4 MiB. Live playback and video dubbing retain their existing behavior.

### Batch voice enrollment rollout

1. Keep the dispatcher voice registry configured with `TTS_VOICE_CLONE_ENABLED=true` and a separate voice admin bearer. Keep its voice S3 configuration and namespace aligned with the batch worker. Existing ready profiles stay in that registry.
2. On existing staging, generate private ACL and environment candidates with `deploy/prepare_staging_video_redis.py --upgrade-voice-clone --output /path/to/private-candidate-dir`. Validate the ACL with Redis 8 before installing and reloading it. On new staging, initialize with both `--enable-universal-video` and `--enable-batch-enrollment`.
3. Generate the additional batch worker IAM policy with `deploy/batch_voice_storage_policy.py --bucket BUCKET --voice-prefix PREFIX`. Merge it with the existing batch worker permissions and issue a fresh session. Export `UAI_ENABLE_VOICE_CLONE=1` and the exact `TTS_VOICE_STORAGE_PREFIX` in that session. The worker uses the same CUDA model for TTS and voice enrollment.
4. Deploy the dispatcher and proxy configuration on staging. Start one Colab with all three engines enabled and verify four available capabilities at `/v1/health/ready`. Run OCR, STT, preset TTS, enrollment with a consented sample, and TTS with the resulting voice. Verify the signed downloads before updating the main domain. Use the [Postman collection](../deploy/Universal_AI_Batch.postman_collection.json) for the API calls.

The voice upload form is a separate multipart POST to the returned S3 URL. Include every returned form field, then the reference audio as `file`. Keep the voice admin bearer on the dispatcher calls.

Video OCR and hybrid jobs also return `text_regions` from `GET /v1/jobs/{id}`. Download this signed JSON to get the display-frame dimensions, millisecond intervals, polygons and pixel rectangles for creating masks. The origin is the top-left of the displayed video with rotation applied. Boxes are recorded at 5 FPS and mapped back from the cropped OCR image. Jobs processed before coordinate export was added need a new submission to generate the file.

For an existing staging Redis, `deploy/prepare_staging_video_redis.py` generates private ACL and worker environment candidates without overwriting the configuration. Back up the ACL, validate the generated file with the staging Redis image, and restart the staging Redis service after installing it. To isolate S3 access from synchronous playback, set `UAI_AWS_ACCESS_KEY_ID`, `UAI_AWS_SECRET_ACCESS_KEY` and `UAI_AWS_SESSION_TOKEN` for the Universal dispatcher signer only. Renew temporary credentials before expiry. Legacy playback continues using its existing S3 credential chain.

All endpoints require a bearer token recognized by the existing tenant auth. Job submission returns `202` while the worker is offline.

| Method and path | Request and behavior |
| --- | --- |
| `POST /v1/video/uploads` | Supply SHA-256 hex, byte size and content type. Send a direct S3 PUT with the returned headers. An identical object can be reused when its checksum already matches. |
| `POST /v1/video/jobs` | Supply `Idempotency-Key`, `media` with the upload fields, and `source_mode` as `ocr`, `stt` or `hybrid`. Choose `output` as `transcript`, `translation` or `video`. Optional fields include `source_language`, `target_language`, `roi`, `priority` and a preset or existing clone ID as `voice`. Video output uses Vietnamese. |
| `GET /v1/video/jobs/{id}` | Returns stage status, attempts, checkpoint count and the reason a READY stage is waiting. A successful job returns signed artifact links. |
| `POST /v1/video/jobs/{id}/cancel` | Fences active attempts and cancels unfinished stages. |
| `POST /v1/video/jobs/{id}/retry` | Reopens a failed job with its immutable inputs, dependencies and verified checkpoints. |

Limits are 512 MiB per input, 30 minutes of decoded media, 1,800 cues, eight active jobs per tenant and 32 active jobs in the namespace. Automatic retry is bounded by the attempt limit and job deadline. Redis retains terminal metadata for seven days.

## Recovery and current processing choices

- Model work is admitted before claim. Redis ready indexes drive scheduling and consumer-group stream entries record pending claims. Lease reconciliation reschedules expired stages and keeps committed checkpoints. OCR, STT and TTS yield after bounded slices. Translation saves each response block. FFmpeg rerenders from committed audio after interruption.
- Parallel scheduling can run same-engine and mixed-engine jobs concurrently in separate model processes. `UAI_GPU_SLOTS` caps the total. The scheduler uses live free VRAM, the configured per-engine peaks and a 15% headroom by default. Cold model loads start one at a time. On CUDA OOM the failed stage retries with its checkpoints, the batch size decreases, and admission drops to one GPU slot for five minutes. In `worker_metrics`, `gpu_slots.by_engine` shows active assignments by engine and `counters.gpu_slots_peak` records the highest overlap.
- The supervisor advertises model readiness after warm-up and logs counts and durations. Paddle and Qwen are isolated from VieNeu. Phase, parallel and adaptive overlap CPU and I/O with GPU processing. Adaptive grows bounded batches, reduces them after OOM and drops GPU overlap when observed throughput falls. The qualified pair remains subject to live memory limits.
- OCR uses a normalized ROI, 5 FPS and timestamps derived from FFmpeg slices. Qwen STT uses fixed eight-second windows with window-level timing. Hybrid keeps source provenance and marks conflicts. The current pipeline groups work within a job. Qwen batches inference. VieNeu groups compatible cues and calls the pinned single-cue synthesis API. Render replaces the source soundtrack, caps speed-up at 1.25× and records clipped overruns. Detailed alignment, VAD and background stem mixing are outside this implementation.
- Voice profile changes fence TTS checkpoints and render commits. Status rechecks the revision before issuing fresh result URLs. Issued S3 URLs remain usable through their configured expiration and storage access policy.

## Benchmark and qualification

Use the notebook benchmark cell or run `python -m universal.benchmark run --fixture fixtures.json --out results` while normal batch and live workers are drained. The harness uses a dedicated loopback Redis per trial and the configured staging S3. Supply at least 12 permitted clips spanning OCR, STT and hybrid, with both fixture lengths and voices represented.

The fixture file is a JSON array. Each item has `name`, `tenant` and `spec`. Spec includes the submitted job fields, `output: "video"`, a media reference with `key`, `size`, `sha256`, `content_type`, `etag` and optional `version`, and a voice object such as `{"id":"truc-ly"}`. Clone fixtures include the pinned stored voice object and a `voice_record` containing the legacy registry hash for the matching staging profile. Keep that file and the output refs private. The harness supplies the selected revisions for all jobs.

The harness executes at least three cold and three warm passes per mode and writes JSON, CSV and a Markdown comparison table. Cold starts with an empty SSD cache and reuses downloaded weights on the same Colab runtime. Warm repeats in the same process. For every candidate pair, compare raw logs and sampled resource peaks. Verify audio/video decoding, OCR and STT CER, cue timing and audio overrun on the same fixture. Record these observations in a JSON review with `report_sha256`, `quality_pass` and a `metrics` object containing `ocr_cer`, `stt_cer`, `cue_timing_error_ms`, `tts_overrun_rate` and `video_decode`.

Run `python -m universal.benchmark qualify --report results/report.json --review quality.json --out evidence.json`. The gate requires complete fixture runs, zero OOM in concurrent/adaptive runs and at least 10% median video minutes/hour improvement over phase for both cold and warm results. Use the generated file as `UAI_CONCURRENCY_EVIDENCE` on the matching T4 configuration. Restrict write access to the evidence file to the staging operator. Experimental overlap runs only in the harness's disposable Redis workflow.

## Rollback

Stop admission by disabling `UAI_VIDEO_ENABLED` and restart the staging dispatcher. Signal the batch worker to drain. Completed checkpoint references remain in Redis and S3 for a later restart. Resume live playback using the earlier notebook or `live` mode with the legacy account. No data migration is required.
