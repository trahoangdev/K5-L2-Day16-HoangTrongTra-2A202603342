# TV1 — Hoàng Trọng Trà

Phạm vi: T01 (dữ liệu), T05 (YOLO), T09 (đề xuất hình học), T15 (kiểm tra và chạy lại).
Không sửa `submission.json`, README chính, `data_manifest.csv`, `selected.csv` hoặc mã CLIP của thành viên khác.

## Môi trường GPU

Từ thư mục B, dùng Python 3.12 và PyTorch CUDA 12.8 trong môi trường riêng:

```powershell
uv venv --python 3.12 src/m1_yolo/.venv
uv pip install --python src/m1_yolo/.venv/Scripts/python.exe -r src/m1_yolo/requirements-cuda.txt
& ./src/m1_yolo/.venv/Scripts/Activate.ps1
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Không cần cài riêng CUDA Toolkit để chạy wheel CUDA. Kiểm tra bằng `verify_gpu.py` để thực sự chạy tensor, convolution và torchvision NMS trên GPU.

## T01 — Kho ảnh và ID dùng chung

```powershell
python src/m1_yolo/prepare_data.py --count 175 --seed 16
```

- Nguồn: COCO 2017 validation; chọn 175 trong 179 ảnh có annotation `car`, `bus` hoặc `truck` và giấy phép ảnh CC BY 2.0/CC BY-SA 2.0 được ghi trong metadata chính thức.
- Cố định ID theo seed 16, không lọc theo nhãn người hay quan hệ người–xe; không thay ảnh dựa trên kết quả đúng/sai.
- Đây là kho COCO được làm giàu theo phương tiện, không phải tập ngẫu nhiên toàn bộ ảnh đường phố; có thể có ảnh không phải cảnh đường phố.
- Chỉ dùng annotation lớp phương tiện để xây dựng pool. Hai phương pháp tìm kiếm không đọc box/nhãn người/caption gốc. Cache annotation nằm trong `.cache` bị Git bỏ qua.
- `data/images/000000xxxxxx.jpg`: ảnh gốc, không sửa byte.
- `outputs/m1_yolo/pool_spec.json`: danh sách sample_id cố định và fingerprint annotation.
- `outputs/m1_yolo/manifest_raw.csv`: 16 cột đầu đúng mẫu đề; các cột thêm cung cấp tên file, kích thước, Flickr URL và giấy phép cho TV3 kiểm tra.
- `sample_id = coco-val2017-<COCO_ID 12 chữ số>`; `file_name = <COCO_ID 12 chữ số>.jpg`. TV2 dùng cặp này để xuất baseline cùng mã.
- Không coi mỗi COCO ID là một cảnh độc lập. `group_id=unknown` cho đến khi QA xác minh.

TV1 kiểm metadata giấy phép để dùng cục bộ trong lab. TV3 hoàn thiện manifest chính, nguồn ghi công tác giả, quyền chia sẻ và nhóm cảnh. `share_allowed=review`: chưa đưa ảnh gốc hoặc grid lên repo công khai. Bộ tải giúp đồng đội tái tạo cùng ảnh và kiểm SHA256. Không chép trạng thái quyền từ raw manifest mà bỏ qua việc kiểm tra của TV3.

## T05/T09 — Chạy YOLO và đề xuất 3 luật

```powershell
python src/m1_yolo/run_yolo.py --device 0
```

YOLOv8s pretrained, `imgsz=640`, `conf=0.25`, `iou=0.7`, `batch=1`, FP32, lớp Ultralytics `0=person`, `2=car`.
YOLO được huấn luyện trên COCO; PoC này đo tìm tình huống trên tập COCO, không chứng minh khả năng tổng quát hóa sang nguồn mới.

`protocol_proposal.json` là **đề xuất để nhóm xem trước khi mở nhãn xác minh**, chưa tự nhận là rubric của TV3. Ba dấu hiệu 2D:

1. Tâm box người ngoài box xe, và diện tích phần giao/diện tích người không quá 0.35.
2. Khoảng cách ngang giữa box người và box xe / chiều rộng box xe không quá 0.25.
3. Chênh lệch đáy hai box / chiều cao lớn hơn của hai box không quá 0.35.

Ưu tiên cặp qua nhiều luật hơn, rồi chất lượng hình học/confidence. Lấy cặp tốt nhất mỗi ảnh; xếp ảnh và phá hòa bằng sample_id. Nếu ít hơn 20 ảnh qua cả 3 luật, vẫn trả đủ top-20 và ghi rõ hàng dự phòng trong `run_summary.json`. Không tự loại kết quả kém sau khi xem nhãn.

Đầu ra:

- `outputs/m1_yolo/detections.json`: toàn bộ box person/car theo pixel ảnh gốc, GPU/runtime, hash trọng số, hash pool và cấu hình. TV2 có thể dùng cho Hybrid.
- `outputs/m1_yolo/proposed.csv`: `method,rank,sample_id`, 20 dòng, rank 1–20. Không có `verified` do máy tự điền.
- `outputs/m1_yolo/ranking_details.json`: điểm, cặp được chọn và từng luật để giải thích lỗi.
- `outputs/m1_yolo/protocol_snapshot.json`: cấu hình dùng thực tế.
- `evidence/grid_proposed.jpg`: ảnh lưới 20 ảnh có box và ID; chỉ dùng cục bộ cho đến khi kiểm quyền chia sẻ. Khi chấm cần mở ảnh gốc để xem đủ độ phân giải.

Người trong cabin, người gần xe theo hình chiếu nhưng xa trong thực tế, đối tượng nhỏ/bị che và poster/phản chiếu đều có thể gây lỗi. Không suy ra đứng yên, xe đỗ, chuyển động hay hành vi kéo dài từ ảnh đơn. TV3 dùng nhận xét độc lập, không dùng điểm hình học làm nhãn thật.

Hybrid là phương pháp mở rộng riêng. Nếu thay proposed bằng Hybrid, chốt thiết kế trước khi đánh giá, không chọn phương pháp chỉ vì thấy nó thắng trên cùng tập đã chấm.

## T15 — Kiểm tra và demo một bước

```powershell
python -m unittest discover -s src/m1_yolo -p test_geometry.py -v
python src/m1_yolo/check_handoff.py
python src/m1_yolo/run_yolo.py --reuse-detections
```

Lệnh cuối tính lại thứ hạng và dựng grid từ detections, kiểm hash ảnh và cấu hình trước khi dùng cache; không cần tải lại mô hình. Có thể demo inference GPU thật bằng `--device 0 --limit 1`; kết quả smoke nằm riêng, không ghi đè kết quả toàn kho.

Chỉ báo hoàn tất bài nộp khi TV2 có baseline, TV3 chấm đủ và hoàn thiện manifest/selected.csv, TV4 cập nhật JSON/báo cáo. `check_handoff.py` tách kiểm tra TV1 khỏi các phụ thuộc chưa xong. Không tự tạo precision hay đổi status bài nộp thành completed.

## Nguồn đã đối chiếu

- COCO tải dữ liệu: https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm
- COCO quyền ảnh/annotation: https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm
- Giấy phép ảnh: https://creativecommons.org/licenses/by/2.0/ và https://creativecommons.org/licenses/by-sa/2.0/
- Ultralytics predict: https://docs.ultralytics.com/modes/predict/
- YOLOv8 và giấy phép AGPL-3.0: https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolov8.md
- PyTorch CUDA: https://pytorch.org/get-started/previous-versions/

Mã TV1 dùng AGPL-3.0-or-later, xem `LICENSE`. Ảnh giữ giấy phép riêng; metadata COCO có giấy phép CC BY 4.0. Không gán giấy phép mã cho ảnh/metadata nguồn.
