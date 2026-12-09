# Distributed TTS cho Lớp Học Chữ

`GET /api/tts` giữ kết nối HTTP đến khi có MP3 trong private S3 bucket. Dispatcher trả `302` với URL GET đã ký. Trình duyệt tự follow redirect trong cả `fetch()` và `new Audio()`. Client chỉ cần biết địa chỉ dịch vụ.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as Dispatcher
    participant R as Redis
    participant W as Colab worker
    participant S as Private S3
    C->>A: GET /api/tts
    A->>R: Lookup cache / join / enqueue
    opt Cache miss
        W->>R: Claim stream entry + lease
        W->>W: VieNeu → PCM → FFmpeg → MP3
        W->>S: Conditional PUT with SHA-256
        W->>R: Fenced commit + cache key + ACK + publish
        R-->>A: Wake up and read durable status
    end
    A-->>C: 302 + signed Location
    C->>S: GET (optional Range)
    S-->>C: 200/206 audio/mpeg
```

## Chạy dispatcher

Luồng OCR, STT và lồng tiếng video trên Colab T4 có hướng dẫn staging riêng. [Universal AI Worker](universal/README.md)

Cần Python 3.11+, Redis 6.2+ kiểu single primary hỗ trợ Streams/Lua/Pub/Sub, và một bucket S3 private có sẵn. Chọn một `REDIS_NAMESPACE` riêng cho mỗi tenant và phiên bản cấu hình worker. Tất cả replica cùng namespace phải thống nhất profile giọng, model, codec, encoder, bucket và region. Khi đổi preset hoặc tham số model ảnh hưởng đến âm thanh, tăng `VOICE_PROFILE_VERSION` và chuyển deployment sang namespace mới.

Từ thư mục gốc, sao chép `dispatcher/.env.example` thành `dispatcher/.env` rồi điền thông số. Thiết lập `S3_REGION` đúng với region của bucket và `REDIS_URL` trỏ tới địa chỉ truy cập được từ container. Khi dùng Docker, build context là thư mục gốc.

```sh
docker build -f dispatcher/Dockerfile -t tts-dispatcher .
docker run --rm --name tts-dispatcher --env-file dispatcher/.env \
  -p 127.0.0.1:8080:8080 tts-dispatcher
```

Cũng có thể chạy trong virtualenv, với ENV đã được export hoặc cấp qua service manager.

```sh
python -m pip install -r dispatcher/requirements.txt
python -m uvicorn dispatcher.app:create_app --factory --host 127.0.0.1 --port 8080 --no-access-log
```

Đặt reverse proxy HTTPS phía trước dispatcher. Tắt access log chứa query string ở cả proxy vì `text` là lời đọc. Tránh ghi `Location`, signed URL và header xác thực vào log. `/health/live` kiểm tra tiến trình. `/health/ready` trả trạng thái Redis và `workers_available`. Redis còn phục vụ cache khi toàn bộ worker offline. Đặt timeout upstream ở proxy lớn hơn `TTS_SYNC_TIMEOUT_MS`; mặc định ứng dụng chờ 5 giây và chấp nhận giá trị tối đa 6 giây.

## Kết nối client

Client Lớp Học Chữ gốc dùng URL tương đối. Có thể giữ nguyên bundle bằng cách route riêng `/api/tts` từ origin hiện tại sang dispatcher. Ví dụ Nginx cho gateway đã có xác thực người dùng. Khi triển khai, render `DISPATCHER_BEARER_SECRET` từ secret manager vào cấu hình gateway và giới hạn truy cập dispatcher từ gateway.

```nginx
location ~ ^/api/tts(?:/voices)?$ {
    access_log off;
    proxy_set_header Authorization "Bearer DISPATCHER_BEARER_SECRET";
    proxy_read_timeout 7s;
    proxy_redirect off;
    proxy_pass http://127.0.0.1:8080;
}
```

Với project đã có cấu hình BASE_URL, dùng một địa chỉ chung cho cả prefetch và phát âm thanh. Địa chỉ đó có thể là gateway kiểm tra session và tự gắn bearer phía server. Cho phép origin của project qua `TTS_CORS_ORIGINS` nếu frontend và gateway khác origin. `TTS_API_KEY` rỗng dành cho mạng nội bộ có lớp kiểm soát truy cập riêng. Giữ AWS credentials và bearer của dispatcher ở phía server.

```js
const url = new URL("/api/tts", TTS_BASE_URL);
url.search = new URLSearchParams({text: "Xin chào", v: "f", rate: "1.25", hype: "1"});
await new Audio(url.href).play();
```

`GET /api/tts/voices` trả JSON gồm `default` và mảng `voices`. Mỗi phần tử chứa `name` và `slug`, ví dụ `{"name":"Thùy Dung","slug":"thuy-dung"}`. Endpoint này đọc được khi worker đang tắt. Dispatcher mặc định bật 25 preset của VieNeu v3 Turbo. Có thể giới hạn lựa chọn bằng `TTS_ENABLED_VOICES`.

| Query | Hành vi |
| --- | --- |
| `text` | Trim như JavaScript, giữ 1.500 đơn vị UTF-16 đầu tiên. Rỗng trả `400 text/plain` với `Thiếu text`. |
| `rate` | `Number(value) \|\| 1`, giới hạn 0,5–1,5. |
| `v` | Lấy `slug` từ `GET /api/tts/voices`, ví dụ `v=thuy-dung`. Alias cũ `f` và `m` vẫn chọn Trúc Ly và Xuân Vĩnh theo cấu hình mặc định. Thiếu hoặc alias lạ dùng giọng mặc định. Tiền tố `clone-` dành riêng cho profile và luôn được kiểm tra. |
| `hype` | Chuỗi `1` tăng gain 40%. Pitch lấy từ ENV, mặc định +6%. |

Cache hit trả `X-TTS-Cache: HIT`. Request mới và request tham gia cùng job trả `MISS`. Mọi redirect có `Cache-Control: no-store`, `X-Request-Id` và URL mới ký. Lỗi tổng hợp trả `500 {"error":"TTS failed"}`. Hết chỗ chờ hoặc queue đầy trả `429` kèm `Retry-After`; lỗi phụ thuộc trả `503`; hết deadline trả `504`. Mở `/docs` hoặc `/openapi.json` trên dispatcher, hoặc xem bản tĩnh ở `dispatcher/openapi.json`.

## Tạo và dùng giọng clone

Admin tạo profile một lần từ bản thu đã được chủ giọng cho phép. Chọn 3–10 giây giọng nói sạch của một người. Dùng WAV hoặc MP3, tối đa 10 MiB và 30 giây theo cấu hình mặc định. SDK đã pin cắt khoảng im lặng ở hai đầu và dùng tối đa 8 giây còn lại. Chọn `denoise=false` nếu muốn giữ nguyên bản thu sạch. Chỉ dùng giọng theo phạm vi được đồng ý và cấm mạo danh để đánh lừa người nghe.

| Yêu cầu | Kết quả |
| --- | --- |
| `POST /api/tts/voices/clone` | Bearer admin và header `Idempotency-Key`. Gửi JSON gồm `name`, `content_type` (`audio/wav` hoặc `audio/mpeg`), `size_bytes`, `sha256` (64 ký tự hex thường), `denoise` và `consent_confirmed: true`. Trả 201 cùng `id`, `slug`, `status` và form S3. Cùng key và metadata trả lại resource đã tạo. Đổi metadata với cùng key trả 409. |
| POST đến `upload.url` | Gửi multipart gồm toàn bộ `upload.fields` và trường `file` cuối cùng chứa đúng bytes đã băm. Form có hạn mặc định 5 phút. Bearer admin chỉ dùng với dispatcher. |
| `POST /api/tts/voices/{id}/complete` | Dùng bearer admin. Dispatcher kiểm tra HEAD trên key đã cấp, ghi lại phiên bản/ETag và xếp một job. Trả 202 khi đã vào queue. |
| `GET /api/tts/voices/{id}` | Dùng bearer admin để poll theo `Retry-After`. Chuỗi trạng thái thông thường là `upload_pending → queued → cloning → ready`. Trạng thái cuối khác gồm `failed`, `expired`, `deleted`. Lỗi enrollment có `error_code`. |
| `GET /api/tts/voices` | Giữ nguyên `{default, voices: [{name, slug}]}`. Dùng bearer playback của tenant để xem các giọng clone READY của mình. |
| `GET /api/tts?text=Xin%20chào&v=clone-…` | Dùng bearer playback. Giọng READY trả 302 với MP3 đã ký theo hợp đồng cũ. ID lạ/đã xóa/khác tenant trả 404. Khi profile chưa sẵn sàng hoặc không có worker phù hợp cho một cache miss, API trả 503. |
| `DELETE /api/tts/voices/{id}` | Dùng bearer admin. Trả 204, bỏ giọng khỏi danh sách và chặn ký URL mới. Gọi lại với cùng owner vẫn trả 204. |

Ví dụ gửi file sau khi nhận JSON từ bước init trong Python với `httpx`:

```python
upload = init_response.json()["upload"]
with open("reference.wav", "rb") as source:
    response = httpx.post(upload["url"], data=upload["fields"],
                          files={"file": ("reference.wav", source, "audio/wav")})
    response.raise_for_status()
```

Tính năng tắt mặc định. Bật `TTS_VOICE_CLONE_ENABLED=true` và cấu hình bearer admin riêng trên dispatcher. Bật `TTS_WORKER_ENABLE_ENROLLMENT=true` trên một GPU CUDA chuyên enrollment, `TTS_WORKER_ENABLE_CLONE_PLAYBACK=true` trên các GPU playback, và `TTS_WORKER_ENABLE_VOICE_CLEANUP=true` trên worker có quyền dọn S3. Mỗi replica đọc cùng registry Redis và profile S3 riêng tư. Dùng `TTS_VOICE_PROFILE_PREWARM=tenant/clone-UUID` để nạp trước profile vào RAM của từng playback worker. Xem quy trình cấp quyền, backup, GC và rollback trong [runbook](deploy/README.md#voice-cloning).

## Redis và S3

- Dùng Redis TLS với ACL giới hạn theo prefix key và kênh `<namespace>:done`. Service cần quyền cho Lua scripts, các lệnh string/hash/sorted set, Streams consumer group, Pub/Sub và kết nối. Cấu hình persistence/AOF trên ổ bền, backup, chính sách `noeviction` và dung lượng cho số job, kết quả cùng cache metadata. `appendfsync always` thích hợp khi phải giữ mọi commit đã xác nhận qua sự cố tiến trình/máy chủ. Redis Cluster phân mảnh cần một thiết kế key-slot khác.
- Queue giới hạn tổng job live đang chờ và đang chạy. Redis TIME quyết định deadline và lease. Cùng tenant, input và profile sẽ join một job. Mỗi dispatcher giữ một subscriber cùng một watcher cho mỗi job đang có HTTP waiter. Khi mất thông báo, watcher đọc lại trạng thái. Khi socket đóng, waiter được tách khỏi job.
- `XREADGROUP` phân phối entry mới. `XAUTOCLAIM` phục hồi entry pending khi hết lease. Token mới ở mỗi attempt chặn worker cũ ghi đè kết quả. Các replica dùng chung tên consumer của stream để giới hạn metadata khi Colab thay runtime; mỗi lease và heartbeat vẫn mang danh tính phiên riêng. Các thao tác hoàn tất, cập nhật cache, ACK, xóa entry và publish chạy trong cùng Lua script.
- Mặc định lease 20 giây dài hơn deadline live 5 giây. Nếu runtime chết, cue hiện tại có thể hết hạn. Các cue mới vẫn đến replica khỏe. Để failover ngay trong một request, cần lease, thời gian claim lại và thời gian tổng hợp còn lại cùng nằm trong deadline. Bài test crash dùng lease ngắn có kiểm soát. Mỗi job mặc định tối đa hai attempt, kể cả lần đầu.
- Dispatcher dùng role có `s3:GetObject`; worker dùng role có `s3:PutObject` trong prefix audio. Bật Block Public Access, truyền qua HTTPS. Nếu bucket dùng SSE-KMS, cấp thêm quyền KMS tương ứng cho các role. Endpoint trả về trong URL phải truy cập được từ trình duyệt.
- Worker dùng conditional PUT vào key riêng cho từng attempt, kiểm tra SHA-256 được S3 xác nhận, sau đó mới commit key thắng vào Redis. Cấu hình bucket lifecycle cho prefix audio dài hơn cả TTL metadata (mặc định 7 ngày) lẫn thời hạn URL đã ký (5 phút), ví dụ 9 ngày. Lifecycle cũng dọn các object mồ côi sau crash. Di chuyển, xóa object sớm hoặc mất mapping Redis có thể làm link lỗi hoặc khiến lần gọi sau phải tổng hợp lại.

CORS mẫu cho **S3 bucket** khi dùng signed URL và không gửi cookie đến S3. Quyền GET vẫn do chữ ký và bucket policy quyết định. Wildcard origin cho phép cả redirect khác origin mà browser gửi `Origin: null`. Có thể giới hạn origin tùy topology sau khi xác nhận bằng browser test.

```json
[{
  "AllowedOrigins": ["*"],
  "AllowedMethods": ["GET", "HEAD"],
  "AllowedHeaders": ["Range"],
  "ExposeHeaders": ["Content-Range", "Accept-Ranges", "Content-Length", "ETag"],
  "MaxAgeSeconds": 300
}]
```

## Colab worker

1. Mở `notebooks/Colab_TTS_Worker.ipynb` trong Colab, chọn GPU runtime khi đã sẵn sàng dùng compute. Cấp quyền Colab Secrets cho `REDIS_URL`, `S3_BUCKET`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` và `AWS_SESSION_TOKEN` nếu dùng session credentials.
2. Đặt `WORKER_ENV` cùng `REDIS_NAMESPACE`, `S3_REGION` và profile với dispatcher. Các giới hạn GPU, độ dài waveform, FFmpeg, Redis, S3, heartbeat, lease và retry nằm trong `worker/.env.example`. Redis và S3 phải nhận được kết nối outbound từ Colab.
3. Chọn Git URL cùng commit đầy đủ trong notebook, hoặc upload ZIP chứa `worker/` và `shared/` ở gốc. Tạo ZIP từ thư mục repo bằng lệnh bên dưới.
4. Chạy lần lượt các ô. Notebook cài dependencies, xác nhận CUDA, tải model và codec theo immutable revision, xác nhận tên preset, warmup cả inference và encoder rồi mới công bố heartbeat. Worker nạp một model mỗi runtime; mặc định xử lý một task mỗi lần. Có thể mở thêm notebook ở runtime khác dùng cùng profile.
5. Giữ ô worker chạy. Worker xử lý mất kết nối Redis với reconnect/backoff. Khi Colab thu hồi runtime, chạy notebook trên runtime mới. Khi ngừng phục vụ, dừng ô rồi chọn **Disconnect and delete runtime** để giải phóng GPU.

```sh
python -c "from pathlib import Path; from zipfile import ZipFile, ZIP_DEFLATED; z=ZipFile('tts-worker.zip','w',ZIP_DEFLATED); [z.write(p) for d in ('worker','shared') for p in Path(d).iterdir() if p.suffix in ('.py','.lua','.txt')]; z.close()"
```

Nếu chạy worker trên máy Linux GPU, cài FFmpeg/ffprobe, dùng cùng Python/CUDA dependencies như notebook, export ENV của service rồi chạy `python -m worker`. VieNeu trả PCM 48 kHz. Worker điều chỉnh pitch/tempo/gain, giới hạn biên độ, encode MP3 mono 24 kHz 96 kbps và xác minh bằng ffprobe. Lần gọi CUDA đang thực thi chịu hard timeout cấu hình riêng. Thời lượng câu dài có thể vượt deadline phát.

## Chạy kiểm thử và benchmark

Trong virtualenv Python 3.11, cài test dependencies. Cần `redis-server`, FFmpeg/ffprobe, SeaweedFS có lệnh `weed mini`, và Chrome/Chromium hỗ trợ MP3 cho toàn bộ suite. Dùng `REDIS_SERVER`, `WEED_BIN` và `CHROME_BIN` để chỉ định đường dẫn executable. Browser test khởi động S3-compatible service, Redis và các ứng dụng ở loopback với dữ liệu tạm. `TTS_BENCH_SAMPLES` đặt số cache miss độc lập cần đo.

```sh
python -m pip install -r requirements-test.txt
python -m playwright install chromium
python -m pytest -q -rs
TTS_BENCH_SAMPLES=30 python -m pytest -q -s tests/test_playback_browser.py
```

Kiểm tra số case skip khi máy thiếu công cụ. Benchmark dùng waveform tổng hợp xác định để đo dispatcher, Redis, encode, upload và thời điểm browser phát. Xem kết quả đã đo và phạm vi xác minh trong [VERIFICATION.md](VERIFICATION.md).
