# Kiểm chứng Voice Cloning API ngày 04-12-2026

Bộ kiểm thử toàn repository chạy trên Windows với Redis, SeaweedFS, FFmpeg/ffprobe, Chrome và bundle client gốc. Kết quả **76 passed trong 66,64 giây**, exit code 0 và không có test skip. Trước khi thêm tính năng, bộ test hiện hành có 43 case. Đã kiểm tra `pip check`, validate schema notebook, parse các cell Python và so sánh OpenAPI tĩnh với `create_app(Settings()).openapi()`.

| Phạm vi | Kết quả đã quan sát |
| --- | --- |
| Hợp đồng cũ | Preset, alias f/m, digest cố định, 302 MISS/HIT, Range 206 và CORS qua Chrome đều đạt. |
| Admin và tenant | Xác thực riêng cho admin, danh sách READY theo tenant, consent, MIME, dung lượng, retry init cùng key, xung đột metadata, quota và giới hạn queue. |
| Upload và enrollment | Client POST file thẳng vào S3 local, dispatcher HEAD; parallel complete chỉ tạo một entry. Đã kiểm tra versioned GET, overwrite trong bucket không version, checksum, lỗi decode/thời lượng/tín hiệu và profile NPZ sai schema. |
| Nhiều replica | Worker A enrollment và B playback đồng thời. B tải profile một lần cho những câu khác nhau. Restart, xóa reference, cache hit khi tất cả worker offline, rồi dùng lại profile đều đạt. |
| Recovery và xóa | Redis AOF hard restart; re-claim sau crash và sau khi upload attempt; chặn token cũ, retry có giới hạn, timeout model child. Tombstone chặn playback commit và trả 404 khi xóa trong lúc ký URL. GC dọn profile/manifest, MP3 đã ký tuân theo thời hạn URL/lifecycle. |
| Quyền vận hành | Chạy luồng registry, stream, heartbeat, publish, cache và GC bằng hai Redis ACL sinh từ cấu hình deploy. |

## Kiểm chứng model trên Tesla T4

Dùng chính bản thu người dùng cung cấp (WAV 48 kHz mono, 15,42 giây). Notebook Colab dùng môi trường đã cài đặt với SDK, model và codec đúng immutable revision ghi trong [kết quả máy đo](verification/voice-clone-t4.json). `tests/cuda_clone_smoke.py` chạy worker model IPC, lưu NPZ và manifest cho cả hai chế độ, đóng model child, xóa WAV đã chuẩn hóa, rồi mở model child mới để đọc lại profile và phát cùng một câu tiếng Việt. Hai lần enrollment đều cho embedding `float32[192]` và codes `int64[100,16]`. Source SDK cắt khoảng im lặng và dùng tối đa 8 giây reference.

| Chế độ trên T4 | Enrollment | Đọc/kiểm tra profile local | Inference | Audio |
| --- | ---: | ---: | ---: | ---: |
| Denoise tắt, chạy đầu tiên | 22,109 s | 1,75 ms | 644 ms | 3,76 s |
| Denoise bật, chạy thứ hai | 5,929 s | 1,06 ms | 665 ms | 4,00 s |

Mỗi chế độ có một mẫu trong lần smoke này. Thứ tự chạy bao gồm chi phí khởi tạo trong lần đầu. Model khởi động ban đầu mất 10,08 s và khởi động lại mất 10,14 s. 54 mẫu `nvidia-smi` ghi nhận mức sử dụng cao nhất của toàn GPU là 1.835 MiB và 99%. Mẫu âm thanh và bản thu được giữ ngoài repository.

Người dùng nghe hai MP3 CUDA cùng câu và chọn bản **tắt denoise** cho bản thu này.

### Luồng API với hai worker trên Colab

`tests/cuda_clone_stack.py` đã chạy đạt trên hai worker có model child độc lập cùng một GPU T4. Dispatcher chạy trong ASGI test client, Redis 7.2.7 và SeaweedFS 4.56 trên loopback của Colab. S3 multipart POST, signed GET và Range 206 đi qua HTTP thật. Cả hai profile READY ngay attempt đầu. Mỗi profile có kích thước 14.086 byte. B chỉ tải profile và manifest một lần cho mỗi giọng. Sau khi dừng cả hai worker, cache vẫn trả 302/HIT. Sau khi xóa raw reference, A khởi động lại, đọc hai profile đã lưu để phát câu mới. DELETE chặn playback và GC dọn được cả profile lẫn manifest. [Báo cáo máy đo](verification/voice-clone-t4-stack.json)

| Số đo (ms) | Denoise tắt | Denoise bật |
| --- | ---: | ---: |
| Init đến READY, worker đã warmup | 2.595 | 8.346 |
| Preset MISS khi A đang enrollment | 1.149 | 1.298 |
| Playback MISS p50 / p95, 4 câu mỗi chế độ | 940 / 1.076 | 942 / 1.209 |
| Playback HIT p50 / p95, 4 câu mỗi chế độ | 4,7 / 6,1 | 4,2 / 5,3 |
| HIT khi cả hai worker offline | 5,5 | 4,7 |
| MISS sau restart và xóa reference | 989 | 845 |

Deadline là 5.000 ms. Báo cáo ghi p50/p95 từng giai đoạn enqueue, chờ, download, decode, enrollment, upload, commit và playback với profile cold/warm. Qua 120 lần lấy mẫu, GPU memory dùng p95 là 2.727 MiB, GPU utilization p95 là 99%. Profile cache đạt 6 hit trên 10 lần tra (4 lần cold do hai giọng trên hai tiến trình). Không có lỗi hay retry trong lượt chạy CUDA này. Số liệu áp dụng cho bộ câu thử trên một T4, với Redis/S3 cùng máy. Độ trễ mạng giữa hai máy Colab độc lập và AWS IAM/KMS trên môi trường triển khai chưa được đo. Các dịch vụ Redis và S3 thử nghiệm đã dừng.

## Kiểm chứng playback ngày 03-12-2026

Lần chạy đầy đủ trả về **40 passed in 31.76s**, exit code 0, không có test bị skip. Chạy trên Windows với Python 3.11.9, Redis 8.12.0, SeaweedFS 4.56, FFmpeg/ffprobe 9.1 và Chrome 158.0.8127.89. Hai service dùng đúng dependencies ở `requirements-test.txt`; `pip check` thành công. Fixture giữ Redis và S3 trên loopback. Worker sử dụng engine sinh sóng 48 kHz xác định.

| Đã chạy | Kết quả quan sát |
| --- | --- |
| Client Lớp Học Chữ | Bundle `voice.ts` từ commit `38daf573a45565c009da35918f0d0c7bb230d963` gọi `voice.say("F: ^Xin chào", true)` trong Chrome. Prefetch trả MP3 200 sau redirect; Audio phát các sự kiện `playing` và `ended`. |
| HTTP playback | Cache miss giữ request mở qua upload, trả 302 rỗng sau commit. Cache hit vẫn redirect khi worker offline. Đã kiểm tra xác thực, UTF-16, rate, giọng mặc định, lỗi synth, 429/503/504, timeout và socket abort. |
| Đồng thời | 20 waiter dùng chung một lượt render, hai worker thực sự chạy song song nhận hai cue riêng. Cả hai nhóm waiter lấy đúng object. |
| Redis | Đã kill tiến trình giữ claim, replica lấy lại pending entry sau lease; token cũ bị từ chối khi renew/fail/finish. Kiểm tra giới hạn retry, deadline, dọn entry mồ côi, ACL theo namespace, dispatcher restart và offline hit. |
| Mất mạng | Đã ngắt kết nối Redis của worker/subscriber, tạm dừng Redis 300 ms, hoàn thành job khi không có subscriber, nhận lại kết quả khi reconnect và phục vụ cue tiếp theo. |
| Media và S3 | Encode, ffprobe và decode MP3 24 kHz mono 96 kbps. Đã đo tốc độ, pitch, gain, limiter; kiểm tra waveform lỗi, giới hạn byte và hard timeout của model process. Worker thực hiện conditional PUT có checksum. Browser fetch qua hai origin; signed GET và Range 206 thành công; GET không ký và URL hết hạn trả 403. |
| Tài liệu | Schema của 8 cell notebook qua `nbformat.validate`, Python trong các cell parse thành công, OpenAPI tĩnh khớp schema mặc định của FastAPI. |

## Benchmark

30 cue độc lập chạy tuần tự sau khi dịch vụ đã sẵn sàng. Mỗi cue có một cache miss, một hit, rồi phát trực tiếp signed URL trên Chrome. Mẫu là tone 0,25 giây. Số liệu cấp tiến trình là CPU tích lũy và RSS lớn nhất trong các lần lấy mẫu; không bao gồm tiến trình FFmpeg con, Redis, S3 hoặc Chrome.

| Giai đoạn | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| HTTP GET → redirect, miss | 110.11 | 152.99 |
| HTTP GET → redirect, hit | 3.09 | 5.25 |
| Redis enqueue → worker claim | 1.68 | 2.86 |
| Sinh tone thay cho inference | 0.18 | 0.29 |
| Sau khi sinh tone → bắt đầu upload, gồm encode và ffprobe | 92.88 | 137.80 |
| Upload tới private S3 local | 6.39 | 9.66 |
| Signed URL → Chrome `playing` | 12.70 | 17.50 |

| Tiến trình | RSS lớn nhất lấy mẫu | CPU trong 30 mẫu |
| --- | ---: | ---: |
| Dispatcher | 73.0 MiB | 187.5 ms |
| Worker với engine tone | 64.9 MiB | 531.2 ms |

Để lặp lại, dùng lệnh benchmark trong README. Để chạy thêm client gốc, checkout commit đã nêu của Lớp Học Chữ rồi chạy lệnh sau trong checkout đó. Trỏ `TTS_ORIGINAL_VOICE_BUNDLE` vào file JS kết quả trước khi chạy pytest của TTS.

```sh
npx --yes esbuild@0.25.12 src/live/voice.ts --bundle --format=iife --global-name=LopHocChu --outfile=voice.bundle.js
```

## Chưa xác minh trên hạ tầng thật

- Máy test không có CUDA. Chưa chạy notebook trong Colab, tải đầy đủ weights, nghe đánh giá giọng VieNeu, đo GPU VRAM, Compute Units, cold start hay độ trễ inference trên câu tiếng Việt thực tế. Các phép đo local không xác nhận SLA 5 giây cho model.
- Chưa triển khai AWS, kiểm tra IAM/KMS/lifecycle thật hoặc chạy soak dài hạn. S3-compatible service local xác nhận những hành vi HTTP và integrity trong bảng. Không tạo tài nguyên cloud tính phí.
- Host không có Docker engine; dispatcher đã chạy qua Uvicorn với dependencies được pin. Dockerfile đã review, chưa build/run image.
- Profile tiếng Anh chưa được xác thực. `en` và `enm` mặc định trả 503. Thời gian chờ HTTP tính ở dispatcher; job deadline tính tại Redis lúc admission, có thể lệch một khoảng bằng độ trễ gửi lệnh.
