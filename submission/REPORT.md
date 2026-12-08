# LAB 22 · Serving model bằng số đo trên máy của nhóm

Nhóm: Nguyễn Ngọc Bách · Máy: Intel Core i7-11800H, RAM WSL2 12 GB, NVIDIA GeForce RTX 3060 Laptop GPU 6 GB · Engine: llama.cpp 1.1.1-dev, build 13093, commit `6e782a1e6`, CUDA · Model dùng để chọn cấu hình: **Qwen3-0.6B** (tier smoke, nhỏ hơn model 8B của đề) · Ngày đo: 08/12/2026.

## Khuyến nghị

Dùng `llama-server` với **Qwen3-0.6B-Q8_0**, `-np 1`, và đặt phần system + tool cố định ở đầu prompt. Q8_0 qua gate KLD và 30 task tiếng Việt; Q4_K_M trượt cả hai cửa. Ở SLO TTFT p95 ≤ 2 s và ITL ≤ 100 ms, knee đo được của `-np 1` là **3,581 req/s**: TTFT p95 **1,85 s**, ITL p95 **12,8 ms**, goodput **2,55 req/s**. Đây là khuyến nghị cho model 0.6B trên laptop này; cần kiểm chất lượng và context dài trước khi triển khai thật.

| Mục | Giá trị | Nguồn |
|---|---:|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf, qua gate | `results/quant.json` |
| Số slot | `-np 1` | `results/sweep.json` |
| Knee dưới SLO | 3,581 req/s | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s; ITL ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Với attention thông thường và KV f16: `bytes/token = 2 × layers × kv_heads × head_dim × 2 byte`. Qwen3-0.6B và 1.7B dùng **114.688 byte/token** (448 MiB tại `-c 4096`); Qwen3-4B và 8B dùng **147.456 byte/token** (576 MiB); Qwen3-14B dùng **163.840 byte/token** (640 MiB). Với model 0.6B ở cùng `-c 4096`, f16 tính 448 MiB và server báo 448 MiB, lệch 0,00%; KV q8_0 tính 238 MiB và server báo 238 MiB, lệch 0,00%. Công thức chỉ áp dụng cho attention chuẩn của các config này, không áp dụng nguyên dạng cho hybrid hoặc MLA.

## 2 · Thứ tự prompt

Dự đoán cần ghi trước khi đo. Nhóm không có bản dự đoán được lưu trước phép đo này, nên không nhận đây là dự đoán trước thực nghiệm. Mỗi biến thể đã chạy 20 lượt trên Qwen3-0.6B-Q8_0:

| Biến thể | TTFT trung vị | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|
| A, reuse 0 | 28 ms | 42 | 2.990 |
| B, reuse 0 | 1.357 ms | 3.018 | 14 |
| B, reuse 256 | 1.241 ms | 3.018 | 14 |

Đặt khối cố định ở đầu cho phép tái sử dụng gần 3.000 token. Giờ thay đổi ở đầu B làm server tính lại gần toàn bộ prompt; B/reuse 0 có TTFT trung vị lớn hơn A khoảng 48 lần. `--cache-reuse 256` không khôi phục prefix cache trong trường hợp này: `cache_n` vẫn chỉ 14, `prompt_n` vẫn 3.018. Chênh lệch TTFT giữa hai lần B có thể do nhiễu đo, không phải do số token cache tăng.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng được ghi vào `submission/gate.json` trước khi chạy Task 3: mean KLD ≤ 0,05; tỷ lệ trùng token đầu ≥ 90%; điểm tiếng Việt giảm tối đa 5 điểm phần trăm so với bản quant lớn nhất. Lý do: giới hạn sai khác phân phối và giữ điểm 30 task tiếng Việt gần bản tham chiếu. Base logits được **tự tạo từ Qwen3-0.6B BF16** trên cùng văn bản KLD, 8 chunk × 512 token. Hai bản quant được tạo từ đúng file BF16 đó; benchmark lặp 3 lần cho mỗi bản.

| Quant | Kích thước | Prefill pp512 token/s | Decode tg128 token/s | Mean KLD | Trùng token đầu | Task tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0,37 GiB | 10.887 ± 1.573 | 198,7 ± 14,3 | 0,0573 | 85,7% | 15/30 | Trượt |
| Qwen3-0.6B-Q8_0 | 0,60 GiB | 16.452 ± 1.880 | 189,7 ± 7,3 | 0,0013 | 97,1% | 22/30 | Qua |

Q4_K_M decode nhanh hơn Q8_0 khoảng 4,7% trong phép đo này, nhưng KLD vượt ngưỡng, tỷ lệ trùng token đầu thấp hơn 90%, và điểm tiếng Việt giảm 23,3 điểm phần trăm so với Q8_0. Prefill Q8_0 đo được nhanh hơn Q4_K_M; không suy ra quant thấp hơn luôn tăng tốc prefill. Cửa 2 về context dài chưa được đo, nên kết quả gate hiện chỉ gồm cửa 1 và cửa 3.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Sweep dùng tải open-loop Poisson, cùng seed 22, 20 request mỗi rate, prefix dùng chung, output cố định 32 token (`ignore_eos`). Server được warm-up mọi slot; context cấp cho mỗi slot là 4.096 token. SLO ghi trước: TTFT p95 ≤ 2 s và ITL ≤ 100 ms. Các mức rate đo bổ sung là 0,7; 0,9; 1,1; 1,3; 1,432; 2,148; 2,864; 3,581 req/s; script dừng một đường khi hai mức liên tiếp có hàng chờ không ổn định.

| Slot | Knee (req/s) | TTFT p95 tại knee | ITL p50 / p95 tại knee | Goodput tại knee |
|---:|---:|---:|---:|---:|
| 1 | **3,581** | 1,85 s | 10,4 / 12,8 ms | **2,55 req/s** |
| 2 | 1,432 | 1,90 s | 9,0 / 10,2 ms | 1,31 req/s |
| 4 | 1,100 | 1,88 s | 16,1 / 29,4 ms | 0,98 req/s |

Ở tải nhẹ 0,7 req/s, ITL p50 lần lượt là khoảng 11, 14, 15 ms cho `-np 1/2/4`: thêm slot không làm decode nhanh hơn. Với `-np 4`, TTFT p95 tăng lên 4,02 s ở 1,3 req/s; với `-np 2`, lên 4,56 s ở 2,148 req/s. Vì vậy chọn `-np 1`, có knee và goodput cao nhất trong các cấu hình đã đo. Knee là rate cao nhất liên tiếp còn đạt TTFT p95, không có lỗi và hàng chờ ổn định; goodput là số request thực hoàn thành đúng cả TTFT và ITL trên giây.

![Knee](../results/sweep.svg)

## Giới hạn

Model 0.6B nhỏ hơn Qwen3-8B của đề; con số throughput và chất lượng không chuyển trực tiếp sang 8B. Nhóm đã thử Qwen3-8B-Q4_K_M trước đó: tại 0,105 req/s, `-np 1` đã có TTFT p95 8,59 s và ITL p50 195 ms, nên không đạt SLO mặc định; vì vậy chuyển sang tier smoke để hoàn tất phép so gate trên máy này. Bộ KLD chỉ có 8 chunk × 512 token và bộ tiếng Việt chỉ 30 task; Q8_0 đúng 22/30 không chứng minh đủ chất lượng cho triển khai thực tế. Mỗi mức tải chỉ có 20 request, nên p95 còn nhiễu; knee 3,581 req/s nằm ở rate cao nhất đã thử cho `-np 1`, **chưa chứng minh đây là giới hạn tối đa**. VRAM trống và tải nền có thể thay đổi; cửa context dài chưa đo. Dự đoán Task 2 không được lưu trước phép đo.
