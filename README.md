# Day 16 · Đề B · Tìm tình huống hiếm từ mô tả

Biến mô tả tình huống thành tiêu chí để kiểm từng kết quả tìm kiếm. So sánh hai cách tìm trên cùng kho. Đây là bài làm theo nhóm.

## Nộp bài theo 4 bước

1. Sao chép cả thư mục mẫu của đề B. Giữ nguyên tên tệp và tiêu đề cột CSV.
2. Mở `submission.json`. Điền mã nhóm vào `group_id` và cấu hình thử nghiệm vào mục `protocol`. Giữ nguyên `schema` và `track`. Đổi `status` thành `completed` nếu đã hoàn thành, hoặc `partial` nếu nộp phần đã làm. Với bài chạy lỗi, ghi bước lỗi, log và hướng sửa trong báo cáo.
3. Điền `data_manifest.csv` và các bảng trong `evidence/` rồi lưu CSV dạng UTF-8. Hoàn thành phần **Khung báo cáo nộp bài** bên dưới.
4. Chuẩn bị một link repo hoặc notebook mà người chấm có quyền xem. Đặt README, JSON và CSV cùng bài nộp. Nếu dùng notebook, đính kèm hoặc liên kết tới các tệp minh chứng từ notebook. Xem thông báo của Lab Coach về kênh nộp, thời hạn và ai cần gửi link.

## Cách làm và ghi kết quả

- Viết tình huống trong `protocol.scenario` và cách xác nhận một kết quả đúng trong `protocol.verification_rule`. Chọn `image` hoặc `clip` cho `evaluation_unit`. Dùng clip nếu tiêu chí đòi bằng chứng theo thời gian.
- Điền `evidence/selected.csv` với `method=baseline` cho cách tìm đơn giản và `method=proposed` cho cách của nhóm. Dùng cùng kho và cùng `K` (số kết quả cần kiểm mỗi cách). Đánh `rank` từ 1 đến `K` cho mỗi cách.
- Kiểm thủ công từng kết quả. Điền `verified=true` nếu đúng tình huống và `false` nếu đã kiểm và kết quả sai. Một mẫu xuất hiện ở cả hai danh sách dùng cùng kết quả xác minh.
- Tính **precision@K = số kết quả đúng trong K kết quả đầu ÷ K**. Ghi tử số, mẫu số, số nhóm cảnh và một ví dụ sai. Nếu chưa xác minh đủ K, nộp các dòng đã kiểm và ghi rõ phần còn thiếu.

## Các cột dễ nhầm

| Trường | Cách điền |
| --- | --- |
| `group_id` | Trong `submission.json` là mã **nhóm học viên**. Trong `data_manifest.csv` là mã **cảnh, chuyến, phiên thu hoặc người tham gia** dùng để gom mẫu liên quan. Dùng `unknown` khi chưa xác định. |
| `sample_id`, `source_item_id` | `sample_id` là mã nhóm đặt để nối manifest với các bảng minh chứng. `source_item_id` là mã mẫu tại nguồn. |
| `role` | `train` = huấn luyện, `dev` = phát triển, `pool` = kho ứng viên hoặc nguồn đang phân tích, `test` = kiểm tra độc lập, `excluded` = loại khỏi thử nghiệm. Mẫu trong danh sách đã chọn phải thuộc `pool`. Tách các nhóm mẫu liên quan khi chúng thuộc những tập cần độc lập. |
| Quyền sử dụng | Ghi nguồn, URL, giấy phép hoặc điều khoản dùng, mục đích dùng, ngày và người kiểm quyền. `rights_status` dùng `allowed`, `review` hoặc `blocked`. `share_allowed` dùng `yes`, `no` hoặc `review`. Đưa mẫu chưa rõ quyền dùng vào `excluded`. Chỉ chia sẻ tư liệu gốc khi có quyền chia sẻ. |
| `seed`, `reference` | `seed` là số nguyên để có thể lặp lại lựa chọn ngẫu nhiên. Dùng `null` cho cách chạy tất định. `reference` ghi vị trí bằng chứng đã kiểm trong báo cáo hoặc tệp được phép chia sẻ. Các cờ trong CSV dùng `true` hoặc `false`. |

## Ví dụ điền mẫu

Các ID, số liệu và nguồn dưới đây là dữ liệu giả lập. Khi nộp, thay bằng dữ liệu của nhóm.

`submission.json`

```json
{
  "schema": "day16-codex-v1",
  "group_id": "NHOM-DEMO",
  "track": "B",
  "status": "completed",
  "protocol": {
    "pool": "kho-demo-v1",
    "evaluation_unit": "clip",
    "baseline": {
      "name": "Lọc theo metadata",
      "seed": null
    },
    "proposed": {
      "name": "Tìm theo mô tả",
      "seed": null
    },
    "split_rule": "Chốt kho clip trước khi tìm.",
    "verification_rule": "Xem từng clip và xác minh người đi bộ di chuyển từ bên này sang bên kia đường.",
    "k": 2,
    "scenario": "Một người đi bộ băng qua đường."
  }
}
```

`data_manifest.csv` minh họa một dòng. Thêm một dòng cho mỗi mẫu dùng trong các bảng minh chứng.

```csv
sample_id,source_name,source_url,source_version,source_item_id,access_date,license_ref,rights_status,approved_use,rights_checked_on,rights_checked_by,share_allowed,transformations,checksum,role,group_id
clip-01,DuLieuDemo,https://example.org/day16-demo,v1,goc-01,2026-11-29,Giay-phep-demo,allowed,lab,2026-11-29,Nguoi-kiem-demo,no,none,,pool,scene-01
```

`evidence/selected.csv`

```csv
method,rank,sample_id,verified,reference
baseline,1,clip-02,false,README.md
baseline,2,clip-03,true,README.md
proposed,1,clip-01,true,README.md
proposed,2,clip-03,true,README.md
```

Kết quả ví dụ: precision@2 của đối chứng là **1/2 (50%)** và của cách nhóm đề xuất là **2/2 (100%)**.

## Khung báo cáo nộp bài

Điền nội dung thật dưới từng mục sau.

### Vấn đề và nghiên cứu

Nhóm tìm ảnh đường phố có ít nhất một người ở bên ngoài khoang xe và đứng sát một chiếc ô tô. Người chấm xem ảnh gốc theo `protocol.verification_rule` trong `submission.json`, ước lượng khoảng cách dưới 1 m từ các dấu hiệu nhìn thấy và loại trường hợp chỉ tình cờ trùng góc chiếu. Ảnh đơn giới hạn khả năng xác minh khoảng cách thực và thời gian người đó đứng cạnh xe.

**Đối chứng.** CLIP ViT-B/32 xếp hạng toàn ảnh theo độ tương đồng với mô tả. Radford và cộng sự (ICML 2021) huấn luyện CLIP để ghép ảnh với văn bản, tạo cơ sở để dùng truy vấn bằng ngôn ngữ tự nhiên cho cách tìm này. [Bài báo CLIP](https://proceedings.mlr.press/v139/radford21a.html)

**Phương pháp đề xuất.** YOLOv8s phát hiện người và ô tô. Ba luật hình học dựa trên vị trí và độ chồng lấn của hai khung bao, khoảng hở ngang và chênh lệch đáy khung giúp xếp hạng các cặp có dấu hiệu ở ngoài xe, đứng gần và cùng lớp chiều sâu. Đây là các dấu hiệu xấp xỉ trên ảnh 2D. Yuksekgonul và cộng sự (ICLR 2023) ghi nhận các mô hình ảnh–văn bản có thể gặp khó khăn với quan hệ giữa các đối tượng, nên nhóm kiểm tra trực tiếp quan hệ người–xe trong bước xếp hạng đề xuất. [Bài báo Bags-of-Words](https://arxiv.org/abs/2210.01936)

**Giả thuyết.** YOLOv8s kết hợp luật hình học sẽ đạt precision@20 cao hơn CLIP toàn ảnh vì bước xếp hạng xét từng cặp người–xe. Hai cách dùng cùng kho 175 ảnh đã chốt. Nhóm kiểm thủ công 20 ảnh đầu mỗi cách theo cùng tiêu chí và ghi precision@20 dưới dạng số ảnh đúng trên 20. Ảnh xuất hiện trong cả hai danh sách dùng cùng kết quả xác minh.

### Dữ liệu và quyền sử dụng

Kho truy hồi gồm 175 ảnh từ COCO 2017 validation, lấy theo seed 16 trong các ảnh có nhãn `car`, `bus` hoặc `truck` và metadata giấy phép ảnh phù hợp. Danh sách ID và SHA‑256 được cố định trong [đặc tả kho](outputs/m1_yolo/pool_spec.json) và [manifest bàn giao của TV1](outputs/m1_yolo/manifest_raw.csv). Cả hai phương pháp xếp hạng cùng kho. Bài này không huấn luyện thêm hay chia tập train/dev/test. Nhãn phương tiện COCO chỉ dùng để tạo kho. Kho vì thế có nhiều ảnh phương tiện và có thể chứa cảnh ngoài đường phố. Số nhóm cảnh độc lập chưa xác định vì 175 ID ảnh không xác lập 175 cảnh khác nhau.

Manifest QA có đủ 175 dòng `pool`, đánh dấu `rights_status=allowed` cho mục đích lab. ID và SHA‑256 khớp manifest bàn giao của TV1. Cả 175 dòng có mã cảnh `unknown`, vì vậy chưa xác định được số cảnh độc lập. [Manifest QA](data_manifest.csv)

Giấy phép trong manifest QA được đối chiếu theo ID và SHA‑256 với metadata COCO của từng ảnh. Kho có 124 ảnh CC BY 2.0 và 51 ảnh CC BY‑SA 2.0. Annotation COCO dùng CC BY 4.0. Trường `share_allowed=yes` của manifest QA đi kèm điều kiện ghi công, dẫn nguồn và tuân thủ điều khoản của từng giấy phép ảnh khi chia sẻ. [Điều khoản COCO](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm) · [Metadata từng ảnh](outputs/m1_yolo/manifest_raw.csv)

YOLOv8s dùng trọng số Ultralytics theo AGPL‑3.0 như ghi trong [cấu hình đã chạy](outputs/m1_yolo/protocol_snapshot.json). Đối chứng dùng checkpoint `openai` của CLIP ViT‑B/32 qua OpenCLIP. Giấy phép mã và trọng số công bố của OpenAI CLIP là MIT. [Giấy phép OpenAI CLIP](https://github.com/openai/CLIP/blob/main/LICENSE)

### Cài đặt và chạy lại

Chạy từ thư mục gốc repo. Dùng Python 3.12 và tạo môi trường riêng cho YOLO và CLIP. Bản chạy YOLO ghi Python 3.12.14, PyTorch `2.9.1+cu128`, torchvision `0.24.1+cu128`, CUDA 12.8, Ultralytics `8.4.215` và GPU NVIDIA GeForce RTX 3050 Laptop. Gói đầy đủ nằm trong [requirements-lock.txt](src/m1_yolo/requirements-lock.txt). [Log kiểm tra GPU](outputs/m1_yolo/gpu_check.json)

```powershell
uv venv --python 3.12 src/m1_yolo/.venv
uv pip install --python src/m1_yolo/.venv/Scripts/python.exe -r src/m1_yolo/requirements-lock.txt
& ./src/m1_yolo/.venv/Scripts/Activate.ps1
python src/m1_yolo/prepare_data.py --count 175 --seed 16
python src/m1_yolo/run_yolo.py --device 0
```

YOLO dùng `yolov8s.pt`, `imgsz=640`, `conf=0.25`, `iou=0.7`, `batch=1` và seed 16. Chương trình kiểm SHA‑256 từng ảnh trước khi chạy và xuất [danh sách proposed](outputs/m1_yolo/proposed.csv). Để demo trong một bước sau khi tải đúng bộ ảnh, chạy `python src/m1_yolo/run_yolo.py --reuse-detections`. Lệnh dựng lại thứ hạng và lưới ảnh từ detections đã lưu, sau khi kiểm dấu vân tay kho ảnh và cấu hình. [Bàn giao YOLO](src/m1_yolo/HANDOFF.md)

TV2 bàn giao model `ViT-B-32`, checkpoint `openai` và 175 điểm ảnh. Lần chạy đối chiếu dùng macOS arm64, CPU và Python `3.12.10`. Cấu hình khớp bảng bàn giao dùng `ViT-B-32` với GELU thường, tệp trọng số OpenAI ở máy cục bộ và prompt `a photo of a person outside and near a car`.

```powershell
python -m pip install torch==2.15.0 torchvision==0.29.2 open-clip-torch==4.2.2 Pillow==13.0.0 matplotlib==3.11.2
curl.exe -fL https://huggingface.co/timm/vit_base_patch32_clip_224.openai/resolve/main/open_clip_model.safetensors -o vit_b32_openai.safetensors
python src/m2_clip/run_clip.py --images-dir data/images --manifest outputs/m1_yolo/manifest_raw.csv --model ViT-B-32 --pretrained vit_b32_openai.safetensors --batch-size 8 --prompt "a photo of a person outside and near a car" --k 20 --out-dir outputs/m2_clip/recheck --grid-out outputs/m2_clip/recheck/grid.jpg
```

Trên macOS dùng `curl` thay cho `curl.exe`. SHA‑256 của trọng số kiểm tra là `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`. Bản chạy đối chiếu khớp 175/175 cặp hạng/ID so với [điểm CLIP bàn giao](outputs/m2_clip/scores_clip.csv), gồm toàn bộ [Top‑20 baseline](outputs/m2_clip/baseline.csv). Chênh lệch tuyệt đối lớn nhất ở điểm cosine làm tròn sáu chữ số là `0.000001`. Các phiên bản trên thuộc lần chạy đối chiếu. Bàn giao TV2 không ghi phiên bản môi trường ban đầu.

### Đối chứng và kết quả

Hai phương pháp xếp hạng cùng kho 175 ảnh với `K=20`. TV3 xác minh đủ 20 ảnh cho mỗi phương pháp. Thứ hạng và ID trong bảng xác minh khớp hai danh sách máy xuất. Năm ảnh xuất hiện trong cả hai danh sách có nhãn nhất quán, nên tổng cộng có 35 ảnh khác nhau được xác minh. [Bảng xác minh](evidence/selected.csv)

| Phương pháp | Ảnh được xếp hạng Top‑20 | Đã xác minh trong CSV | Precision@20 |
| --- | ---: | ---: | --- |
| CLIP ViT‑B/32 toàn ảnh | 20 | 20 | 2/20 (10%) |
| YOLOv8s + ba luật hình học | 20 | 20 | 3/20 (15%) |

Theo bảng chấm, CLIP đúng ở hạng 2 và 9, YOLO đúng ở hạng 2, 7 và 11. Trên kho này, YOLO tìm thêm một ảnh đúng trong Top‑20, cao hơn 5 điểm phần trăm. Cả hai cùng đạt 2/10 (20%) trong Top‑10. Chênh lệch dựa trên một ảnh và kho được làm giàu theo phương tiện, nên kết luận chỉ áp dụng cho lần thử này. Toàn bộ 20 ứng viên YOLO qua đủ ba luật hình học, trong đó 3 ảnh được TV3 xác minh đúng. [Tóm tắt chạy YOLO](outputs/m1_yolo/run_summary.json)

Bảng `selected.csv` tham chiếu lưới baseline cục bộ. Lệnh CLIP ở mục chạy lại tạo được lưới đó tại đường dẫn trong `--grid-out`. Có thể đối chiếu thứ hạng trực tiếp qua hai CSV và dùng các ca lỗi đã lưu để xem ví dụ.

### Phân tích lỗi và bước tiếp theo

- **CLIP, hạng 1** (`coco-val2017-000000097679`). Người chấm ghi có ô tô đỗ trong bãi và không thấy người, nên ảnh bị loại theo điều kiện hiện diện đồng thời người và xe. TV3 ghi ca này dưới tên `error_04.jpg`.
- **CLIP, hạng 8** (`coco-val2017-000000102805`). Người ở tiền cảnh còn ô tô ở xa. Ảnh có đồng xuất hiện hai đối tượng nhưng không cho thấy người đứng sát xe theo rubric. TV3 ghi ca này dưới tên `error_03.jpg`.
- **YOLO, hạng 4** (`coco-val2017-000000398742`). TV3 chấm sai. Ghi chú của TV1 mô tả người ở tiền cảnh và xe nhỏ ở hậu cảnh. Hình chiếu 2D có thể làm khoảng hở ngang và chênh lệch đáy khung có vẻ nhỏ. [Ghi chú QA của YOLO](outputs/m1_yolo/qa_notes.json)

Bước tiếp theo là thử thêm tín hiệu chiều sâu hoặc tỷ lệ tương đối của người và xe trên một kho phát triển riêng, rồi kiểm xem có giảm các ca sai do phối cảnh hay không.

### Demo và đóng góp

| Thành viên | Đóng góp có minh chứng |
| --- | --- |
| Hoàng Trọng Trà (TV1) | Chuẩn bị kho ảnh, chạy YOLO trên CUDA và xuất Top‑20 bằng ba luật hình học. |
| Dương Quốc Anh (TV2) | Chạy CLIP toàn ảnh, xuất điểm toàn kho và Top‑20. Bàn giao thêm [danh sách Hybrid Crop+CLIP](outputs/m2_clip/hybrid.csv) cho thử nghiệm mở rộng. |
| Hoàng Quốc Chung (TV3) | Chốt rubric, bàn giao manifest và xác minh 40 kết quả của hai phương pháp. |
| Phùng Danh Khoa (TV4) | Ghi protocol, cơ sở nghiên cứu, dữ liệu, cấu hình chạy lại, kết quả có xác minh và phân tích lỗi trong báo cáo. |

TV1 đã lưu log chạy GPU. Khi chuẩn bị báo cáo, nhóm chạy lại `python src/m1_yolo/run_yolo.py --reuse-detections` trên 175 ảnh khớp SHA‑256, tạo được lưới ảnh cục bộ và đối chiếu khớp cả 20 cặp hạng/ID với danh sách đã bàn giao. Demo mở `outputs/m1_yolo/proposed.csv` và giải thích vì sao ảnh có người và xe ở hai lớp chiều sâu vẫn có thể qua luật hình học. [Biên bản kiểm tra đầu ra TV1](outputs/m1_yolo/validation_report.json)
