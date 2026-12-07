# LAB 21 · Báo cáo (1 trang)

Nhóm: Trịnh Tuấn Phong (2A202603781) · Máy: Google Colab Pro (NVIDIA L4 GPU, 23 GB VRAM) · Adapter: live do học viên tự train
Đường: LogiX (mặc định) · Model: Qwen/Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-TrinhTuanPhong-2A202603781-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1DR0gssB5aYJdFyEdKToAhuyXVl5yQQQN?usp=sharing · Công cụ AI đã dùng: Antigravity (giải thích khái niệm, đọc log, rà soát báo cáo; không tạo hay sửa số liệu)

## 1 · Mask audit
Ở chế độ chuẩn `decision` trên dòng mẫu `A-0002` (quyết định 3/4), chỉ **37 / 1.194 token (3.1%)** thuộc quyết định cuối `<tool_call>…</tool_call><|im_end|>` được tính loss; toàn bộ system prompt, schema 6 tool, yêu cầu user, các lượt trước và khối `<tool_response>` bị loại khỏi loss (`tool_results_supervised = False`, `prompt_alignment_ok = True`). Tool result không được tính loss vì đó là dữ liệu do database/thế giới trả về chứ không phải phát ngôn của model — tính loss lên nó (như chế độ `everything`, 1.194/1.194 token) sẽ dạy model tự bịa observation. Ngoài ra, tách mỗi quyết định thành một dòng riêng khắc phục việc Qwen3 chỉ chèn `<think>\n\n</think>` ở lượt assistant cuối (nếu render cả trajectory chỉ 1/4 lượt khớp prefix inference).

## 2 · Train
Config: `r = 16`, `α = 32`, `dropout = 0.05`, `target_modules = all-linear`, `lr = 2e-4` (cosine, warmup 10), `epochs = 1.0`, `effective_batch = 8`, `bf16`, `seed = 21` (`10,092,544 / 606,142,464 = 1.67%` trainable params) · rows: **1.040** (từ 1.058 trajectory → 782 PASS → 727 sau khử trùng, 3.1% token supervised, split theo `task_id` có `assert_no_leak`) · thời gian: **5.6 phút**.
Training loss giảm nhanh từ `0.6823` (step 5) xuống `0.0042` (step 130, trung bình `0.0639`), nhưng không dùng loss để kết luận vì loss thấp trên tập train có thể chỉ phản ánh học vẹt hoặc làm hỏng contract khác; chỉ kết quả chạy tool/SQL thật trên tập dev ở mục 3 mới trả lời được chất lượng mô hình.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3, 60 dev tasks / contract, tất cả run `live`)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.27 (0.2667) | 13245 |
| adapted | zero | 0.95 (0.9500) | 3441 |
| regression: contract còn lại (SQL) | base → adapted (cùng `few`) | 0.17 → 0.37 (0.1667 → 0.3667, Δ = +0.20) | 1748 → 1179 |

Kết luận: LoRA SFT **thắng áp đảo** prompt mạnh nhất của base (`few`, vì `base·zero` chỉ đạt `0.08`) trên contract `tool`: `pass^3` tăng từ **0.27 → 0.95** (+68.3 điểm phần trăm, `pass^1 = 0.98`, chỉ còn 4/180 lượt hỏng chủ yếu do chưa đổi trạng thái xe hoặc quên gọi `get_shipment`), đồng thời tiết kiệm gần 74% chi phí token (**13.245 → 3.441** token/lượt giải đúng nhờ prompt ngắn gần một nửa: 1.054 vs 1.919 tok/call và tỉ lệ thành công cao). Trên contract không được train (`sql`), adapter không gây suy giảm mà còn giúp tăng `pass^3` từ **0.17 → 0.37** nhờ kéo tỉ lệ tuân thủ định dạng ```` ```sql ```` từ `0.73` lên `0.99` và quen ngữ cảnh miền LogiX, dù độ chính xác tuyệt đối vẫn còn hạn chế vì logic SQL chưa được train.

## 4 · Export (30 dev tasks `tool`, k = 3, `same_task_ids = true`, `template_kwargs_sent = true`)
| file | MB | pass^k |
|---|---|---|
| trước export (HF, cùng 30 task) | — | 0.93 (0.9333) |
| `n21-f16.gguf` | 1198.2 | 0.97 (0.9667) |
| `n21-Q8_0.gguf` | 639.4 | 0.97 (0.9667) |
| `n21-Q4_K_M.gguf` | 396.7 | 0.87 (0.8667) |

Chat template nằm đầy đủ trong GGUF (`template_in_gguf = true`, 4.168 ký tự) và cả 3 file giữ `format = 1.00` trên `llama-server --jinja`. Export sang `f16` và nén `Q8_0` không làm mất điểm (chênh `0.93 → 0.97` chỉ là dao động 1/30 task khi sampling `temperature = 0.7`), biến `n21-Q8_0.gguf` (639.4 MB) thành điểm ngọt triển khai; ngược lại nén mạnh xuống 4-bit (`n21-Q4_K_M.gguf`) làm tụt `pass^3` xuống `0.87` (7/90 lượt hỏng do bỏ sót bước huỷ lô hoặc đổi trạng thái xe).

## 5 · Điều chúng tôi chưa chắc
- Quy mô mẫu đánh giá còn khiêm tốn (60 dev tasks ở mục 3, 30 dev tasks ở mục 4) và `k = 3` ở `temperature = 0.7` nên biên dao động sampling vẫn ở mức ±1–2 task (~3–6%).
- Chỉ chạy trên một `seed = 21` cố định và một cấu hình siêu tham số; chưa đánh giá phương sai khi đổi seed.
- Dữ liệu LogiX-VN là synthetic với 6 tool và 5 luật cố định; ngoài regression trên `sql` (vẫn chung miền LogiX), chưa đo ảnh hưởng của adapter lên các tác vụ ngôn ngữ tổng quát ngoài miền.

## 6 · Thí nghiệm Bonus (+10 điểm · bằng chứng lưu tại `results/bonus/`)

### 6.1 · Export với `--no-template-kwargs` (+2 · `results/bonus/b1/`)
So sánh cùng 2 file GGUF (`n21-f16.gguf`, `n21-Q8_0.gguf`) trên cùng 30 dev tasks `tool` (`k = 3`), chỉ khác việc không gửi `enable_thinking=false` (`template_kwargs_sent = false`):

| File GGUF | Có `enable_thinking=false` (`pass^3` / `pass^1` / `format` / `tok/solved`) | `--no-template-kwargs` (`pass^3` / `pass^1` / `format` / `tok/solved`) |
|---|---|---|
| `n21-f16.gguf` | `0.97` / `0.99` / `1.00` / `2991` | **`0.27` (`0.2667`)** / `0.40` / `0.87` / `4658` |
| `n21-Q8_0.gguf` | `0.97` / `0.99` / `1.00` / `2991` | **`0.30` (`0.3000`)** / `0.42` / `0.90` / `4378` |

**Giải thích:** Bỏ `enable_thinking=false` làm `llama-server --jinja` bật lại thinking mode mặc định của Qwen3, gây lệch prefix so với lúc train (`<think>\n\n</think>\n\n`) và khiến model tiêu hao token sinh `<think>...</think>` rồi bị cắt trước khi hoàn tất câu trả lời (`"không có câu trả lời cuối"` chiếm 41–42 lượt hỏng, `format` tụt từ `1.00` xuống `0.87–0.90`). Dù cùng file trọng số, chỉ lệch một cờ template phía server đã làm mất gần 70 điểm % `pass^3`.

### 6.2 · So sánh `--target q_proj,v_proj` vs `all-linear` ở số tham số tương đương (+3 · `results/bonus/b2/`)
Trên Qwen3-0.6B (28 lớp), `all-linear` (`r = 16, α = 32`) có `10,092,544` tham số; chọn `q_proj,v_proj` với **`r = 70, α = 140`** (giữ nguyên α/r = 2, `lr = 2e-4`, 1 epoch) cho **`10,035,200`** tham số (tương đương 99.43%):

| Cấu hình | Trainable params | Thời gian train | `tool` (`zero`) `pass^3` / `pass^1` / `tok/solved` | `sql` regression (`few`) `pass^3` / `pass^1` / `format` |
|---|---|---|---|---|
| `all-linear` (`r=16, α=32`) | `10,092,544` (1.67%) | 5.6 phút | `0.95` / `0.98` / `3441` | **`0.37` (`0.3667`)** / `0.43` / `0.99` |
| `q_proj,v_proj` (`r=70, α=140`) | `10,035,200` (1.66%) | 4.5 phút | **`1.00` (`1.0000`)** / `1.00` / `3396` | `0.25` (`0.2500`) / `0.36` / `0.99` |

**Nhận xét:** Ở bài toán LogiX `tool` (nơi 5 luật và 6 schema đã có sẵn trong prompt, việc chính là chú ý đúng trường trong `<tool_response>` để định tuyến tool), `q_proj,v_proj` rank cao (`r = 70`) đạt tới `1.00` (180/180 lượt PASS) và train nhanh hơn ~20%. Tuy nhiên, trên contract không được train (`sql`), `all-linear` giữ chất lượng tốt hơn rõ rệt (`0.37` vs `0.25`, chênh +12 điểm %), cho thấy phân bổ cập nhật nhẹ trên toàn bộ Attention + MLP ít làm xáo trộn năng lực ngoài tác vụ train hơn là dồn rank rất lớn vào riêng `q_proj,v_proj`.

### 6.3 · Train cả hai contract `--contracts tool sql` (+5 · `results/bonus/b3/`)
Train cùng cấu hình chuẩn (`r = 16, α = 32, all-linear, lr = 2e-4, 1 epoch`) trên **1.407 dòng** (`1.040` tool + `367` sql, 3.8% supervised tokens, 7.3 phút), đánh giá trên cùng 60 dev tasks (`k = 3`, `live`):

| Mô hình | `tool` (`zero`) `pass^3` / `tok/solved` | `sql` (`zero`) `pass^3` / `tok/solved` | `sql` (`few`) `pass^3` / `tok/solved` |
|---|---|---|---|
| `base` | `0.08` / `16215` (`few`: `0.27` / `13245`) | — | `0.17` / `1748` |
| `n21-lora` (`tool` only) | `0.95` / `3441` | — | `0.37` / `1179` |
| `n21-both` (`tool + sql`) | **`0.97` (`0.9667`)** / `3434` | **`0.97` (`0.9667`)** / **`297`** | `0.82` (`0.8167`) / `614` |

**Nhận xét:** Multi-task SFT trên cả hai contract không gây tranh chấp dung lượng: `tool` giữ vững (`0.95 → 0.97`), trong khi `sql (zero)` tăng vọt lên **`0.97`** (`pass^1 = 0.98`, `format = 1.00`) với chi phí chỉ `297` token/lượt giải đúng (rẻ hơn 5.9 lần `base-sql-few`). Đáng chú ý, `both-sql-zero` (`0.97`) vượt xa `both-sql-few` (`0.82`) do adapter được train ở định dạng `zero-shot` nên nhồi thêm ví dụ `few-shot` gây lệch phân phối prompt.
**Khi đã train cả 2 contract thì đo regression bằng gì?** Do LogiX không còn contract nội bộ chưa train, ta phải đo regression bằng **tập đánh giá ngoài tập train (out-of-distribution)** gồm: (1) một tác vụ nghiệp vụ mới chưa train (ví dụ tóm tắt khiếu nại / trả lời chính sách tiếng Việt tự nhiên không gọi tool), (2) benchmark năng lực tổng quát chuẩn (như IFEval, GSM8K, MMLU hoặc hội thoại tự do) để phát hiện *catastrophic forgetting*, và (3) bộ câu hỏi giao tiếp thông thường để kiểm tra *mode collapse* (model có bị ám ảnh sinh thừa `<tool_call>` hoặc ```` ```sql ```` khi không cần thiết không).
