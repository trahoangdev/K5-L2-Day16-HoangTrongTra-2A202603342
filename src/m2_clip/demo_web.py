"""
Web Demo Cục Bộ (Không cần cài thêm thư viện — dùng sẵn http.server + CLIP đã cài).
Tính năng:
  1. Xem & so sánh Top-20 của Baseline (CLIP), Proposed (YOLO + 3 luật), và Hybrid (YOLO Crop + CLIP).
  2. Tìm kiếm trực tiếp bằng Prompt tự do trên 175 ảnh (< 0.1 giây sau khi nạp cache vector ảnh).

Cách chạy:
  python src/m2_clip/demo_web.py
Sau đó mở trình duyệt tại: http://127.0.0.1:8000
"""

import csv
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import open_clip
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
IMAGES_DIR = ROOT / "data" / "images"
MANIFEST_PATH = ROOT / "outputs" / "m1_yolo" / "manifest_raw.csv"
PRETRAINED_PATH = Path(r"C:\Users\ADMIN\.cache\vit_b_32_openai.safetensors")

STATE: dict = {
    "items": [],
    "id_to_file": {},
    "img_features": None,
    "model": None,
    "tokenizer": None,
    "device": "cpu",
}


def load_manifest() -> tuple[list[tuple[str, str]], dict[str, str]]:
    items = []
    id_to_file = {}
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["sample_id"].strip()
            fname = row["file_name"].strip()
            if (IMAGES_DIR / fname).exists():
                items.append((sid, fname))
                id_to_file[sid] = fname
    return items, id_to_file


def read_ranked_csv(path: Path, score_map: dict[str, float] | None = None) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["sample_id"].strip()
            fname = STATE["id_to_file"].get(sid, "")
            if not fname:
                continue
            out.append({
                "rank": int(row["rank"]),
                "sample_id": sid,
                "filename": fname,
                "score": score_map.get(sid) if score_map else None,
            })
    return out


def init_clip_cache() -> None:
    items, id_to_file = load_manifest()
    STATE["items"] = items
    STATE["id_to_file"] = id_to_file
    print(f"[INFO] Đã nạp {len(items)} ảnh từ {MANIFEST_PATH.name}. Đang mã hóa CLIP cache (chỉ 1 lần)...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pretrained = str(PRETRAINED_PATH) if PRETRAINED_PATH.exists() else "openai"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model = model.to(device).eval()

    feats = []
    batch_size = 16
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        tensors = [preprocess(Image.open(IMAGES_DIR / fn).convert("RGB")) for _, fn in batch]
        with torch.no_grad():
            f = model.encode_image(torch.stack(tensors).to(device))
            f = f / f.norm(dim=-1, keepdim=True)
            feats.append(f.cpu())

    STATE["img_features"] = torch.cat(feats, dim=0)
    STATE["model"] = model
    STATE["tokenizer"] = tokenizer
    STATE["device"] = device
    print("[READY] Đã cache xong 175 vector ảnh! Tìm theo prompt mới chỉ mất < 0.1 giây.")


def live_search(prompt: str, k: int = 20) -> list[dict]:
    with torch.no_grad():
        tokens = STATE["tokenizer"]([prompt]).to(STATE["device"])
        tf = STATE["model"].encode_text(tokens)
        tf = (tf / tf.norm(dim=-1, keepdim=True)).cpu()
        sims = (STATE["img_features"] @ tf.T).squeeze(-1).tolist()

    scored = [
        {"sample_id": sid, "filename": fn, "score": float(s)}
        for (sid, fn), s in zip(STATE["items"], sims)
    ]
    scored.sort(key=lambda x: (-x["score"], x["sample_id"]))
    top = scored[: min(k, len(scored))]
    for idx, item in enumerate(top, start=1):
        item["rank"] = idx
    return top


HTML_PAGE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Day 16 · Đề B — Web Demo (CLIP vs YOLO + Luật không gian)</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
  header { background: #1e293b; padding: 16px 24px; border-bottom: 1px solid #334155; }
  h1 { margin: 0 0 6px; font-size: 20px; color: #38bdf8; }
  .sub { margin: 0; font-size: 13px; color: #94a3b8; }
  .bar { display: flex; flex-wrap: wrap; gap: 10px; padding: 14px 24px 8px; background: #1e293b; align-items: center; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; padding: 6px 24px 12px; background: #1e293b; border-bottom: 1px solid #334155; align-items: center; }
  .chips span { font-size: 12px; color: #94a3b8; }
  .chip { padding: 4px 10px; font-size: 12px; border-radius: 999px; background: #0f172a; border: 1px solid #475569; color: #cbd5e1; cursor: pointer; font-weight: 500; }
  .chip:hover { border-color: #38bdf8; color: #38bdf8; }
  button { padding: 8px 14px; border-radius: 8px; border: 1px solid #475569; background: #334155; color: #f8fafc; cursor: pointer; font-weight: 600; }
  button.active, button.primary { background: #0284c7; border-color: #38bdf8; }
  button:hover { filter: brightness(1.12); }
  input[type=text] { flex: 1; min-width: 280px; padding: 9px 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14px; }
  select { padding: 8px 10px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; }
  #status { padding: 8px 24px 4px; font-size: 13px; color: #cbd5e1; }
  #explain { margin: 12px 24px 4px; padding: 12px 16px; border-radius: 10px; background: #1e293b; border-left: 4px solid #38bdf8; font-size: 13px; line-height: 1.55; color: #e2e8f0; }
  #explain b { color: #38bdf8; }
  #explain .limit { display: block; margin-top: 6px; font-size: 12px; color: #fbbf24; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; padding: 12px 24px 32px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; overflow: hidden; transition: transform .12s; }
  .card:hover { transform: translateY(-2px); border-color: #38bdf8; }
  .card img { width: 100%; height: 175px; object-fit: cover; display: block; cursor: zoom-in; }
  .meta { padding: 8px 10px; font-size: 12px; }
  .rank { display: inline-block; background: #0284c7; color: #fff; padding: 2px 7px; border-radius: 999px; font-weight: 700; margin-right: 6px; }
  .sid { color: #e2e8f0; font-family: monospace; font-size: 11px; }
  .score { color: #34d399; font-weight: 600; margin-top: 4px; }
  #modal { display:none; position:fixed; inset:0; background:rgba(0,0,0,.85); align-items:center; justify-content:center; z-index:99; }
  #modal img { max-width:92vw; max-height:90vh; border-radius:8px; }
  .ev-wrap { padding: 12px 24px 32px; display: grid; gap: 16px; }
  .ev-box { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
  .ev-box h3 { margin: 0 0 10px; font-size: 15px; color: #38bdf8; }
  table.ev { width: 100%; border-collapse: collapse; font-size: 13px; }
  table.ev th, table.ev td { border: 1px solid #334155; padding: 8px 10px; text-align: left; }
  table.ev th { background: #0f172a; color: #94a3b8; }
  .ok { color: #34d399; font-weight: 700; } .wait { color: #fbbf24; font-weight: 700; }
</style>
</head>
<body>
<header>
  <h1>Day 16 · Đề B — Demo Tìm Tình Huống Hiếm Trên 175 Ảnh COCO 2017 Val</h1>
  <p class="sub">Nhóm 4 thành viên: <b>Hoàng Trọng Trà</b> (TV1: Data &amp; YOLO) · <b>Dương Quốc Anh</b> (TV2: CLIP &amp; Hybrid) · <b>Hoàng Quốc Chung</b> (TV3: QA &amp; Kiểm chứng) · <b>Phùng Danh Khoa</b> (TV4: Research &amp; Báo cáo)</p>
</header>
<div class="bar">
  <button id="btn-baseline" class="active" onclick="loadMethod('baseline')">Baseline: CLIP</button>
  <button id="btn-proposed" onclick="loadMethod('proposed')">Proposed: YOLO + 3 luật</button>
  <button id="btn-hybrid" onclick="loadMethod('hybrid')">Mở rộng: Hybrid Crop+CLIP</button>
  <button id="btn-evidence" onclick="loadEvidence()">Bằng chứng &amp; Số liệu</button>
  <span style="color:#475569">|</span>
  <input id="prompt" list="prompt-list" type="text" value="a photo of a person outside and near a car" placeholder="Nhập hoặc chọn prompt gợi ý..." />
  <datalist id="prompt-list">
    <option value="a photo of a person outside and near a car"></option>
    <option value="a photo of a bus on a city street"></option>
    <option value="a photo of a truck on the road"></option>
    <option value="a person riding a bicycle near a car"></option>
    <option value="a pedestrian crossing the street"></option>
    <option value="a street scene with cars at night"></option>
  </datalist>
  <select id="topk"><option value="10">Top 10</option><option value="20" selected>Top 20</option></select>
  <button class="primary" onclick="runLiveSearch()">Tìm theo Prompt (Live)</button>
</div>
<div class="chips">
  <span>Gợi ý prompt nhanh:</span>
  <button class="chip" onclick="usePrompt('a photo of a person outside and near a car')">Người ngoài &amp; gần ô tô</button>
  <button class="chip" onclick="usePrompt('a photo of a bus on a city street')">Xe buýt trên phố</button>
  <button class="chip" onclick="usePrompt('a photo of a truck on the road')">Xe tải trên đường</button>
  <button class="chip" onclick="usePrompt('a person riding a bicycle near a car')">Người đi xe đạp gần ô tô</button>
  <button class="chip" onclick="usePrompt('a pedestrian crossing the street')">Người đi bộ sang đường</button>
  <button class="chip" onclick="usePrompt('a street scene with cars at night')">Đường phố ban đêm</button>
</div>
<div id="explain"></div>
<div id="status">Đang tải...</div>
<div id="grid" class="grid"></div>
<div id="modal" onclick="this.style.display='none'"><img id="modal-img" /></div>
<script>
const EXPLAINS = {
  baseline: `<b>Baseline — CLIP toàn ảnh (ViT-B-32 OpenAI):</b> Đưa toàn bộ ảnh + prompt <i>"a photo of a person outside and near a car"</i> qua CLIP để xếp hạng theo Cosine Similarity. Dễ mắc lỗi <i>bag-of-words</i> (có người và xe nhưng đứng xa nhau).<span class="limit">⚠ Giới hạn ảnh tĩnh: Không kết luận được xe đang chạy/đỗ hay hành vi kéo dài theo thời gian.</span>`,
  proposed: `<b>Proposed — YOLOv8s + 3 luật hình học 2D:</b> Phát hiện từng cặp (person, car) và lọc qua 3 luật: (1) <b>Ngoài xe</b>: tâm người ngoài box xe &amp; giao nhau &le; 35%; (2) <b>Gần ngang</b>: khoảng cách ngang &le; 25% chiều rộng xe; (3) <b>Cùng độ sâu</b>: chênh lệch đáy box &le; 35% chiều cao lớn hơn.<span class="limit">⚠ Giới hạn 2D: Vẫn có thể nhầm do ảo giác góc chụp 2D hoặc người ngồi sát cửa kính cabin.</span>`,
  hybrid: `<b>Mở rộng — Hybrid (YOLO Crop + CLIP Rerank):</b> Lấy các cặp (person, car) gần nhau từ YOLO, <b>cắt (crop) đúng vùng cặp đối tượng</b> (+15% viền) rồi cho CLIP chấm điểm lại theo prompt gốc để loại nhiễu nền và giảm lỗi <i>bag-of-words</i>.<span class="limit">ℹ Nhánh mở rộng báo cáo độc lập (không thay thế hậu kiểm cho Proposed).</span>`,
  live: `<b>Tìm kiếm Live theo Prompt (CLIP Cache &lt; 0.1s):</b> 175 vector ảnh COCO 2017 Val đã được mã hóa sẵn trong RAM. Mỗi câu prompt mới chỉ mã hóa 1 vector chữ rồi nhân ma trận để trả về Top-K ngay lập tức.`
};
function setActive(id) {
  ['btn-baseline','btn-proposed','btn-hybrid','btn-evidence'].forEach(b => document.getElementById(b).classList.remove('active'));
  if (id) document.getElementById(id).classList.add('active');
}
async function loadEvidence() {
  setActive('btn-evidence');
  document.getElementById('explain').innerHTML = `<b>Bằng chứng &amp; Số liệu thực tế từ Repo:</b> Tự động đọc trực tiếp từ <code>submission.json</code>, <code>manifest_raw.csv</code>, <code>baseline.csv</code>, <code>proposed.csv</code> và <code>evidence/selected.csv</code> trên đĩa.`;
  document.getElementById('status').textContent = 'Đang tổng hợp bằng chứng...';
  const res = await fetch('/api/evidence');
  const d = await res.json();
  document.getElementById('status').textContent = 'Đã đồng bộ dữ liệu bằng chứng trực tiếp từ thư mục dự án.';
  const g = document.getElementById('grid');
  g.className = 'ev-wrap';
  const precRows = ['baseline','proposed'].map(m => {
    const p = d.precision[m];
    return `<tr><td><b>${m}</b></td><td>${p.p10_text}</td><td>${p.p20_text}</td><td>${p.verified_count}/${p.total} đã chấm</td></tr>`;
  }).join('');
  const fileRows = d.files.map(f => `<tr><td><code>${f.path}</code></td><td>${f.role}</td><td class="${f.exists?'ok':'wait'}">${f.exists?'✅ Có sẵn ('+f.rows+')':'⏳ Chưa có'}</td></tr>`).join('');
  const errHtml = (d.errors && d.errors.length)
    ? `<div class="ev-box"><h3>4. Ví dụ ảnh lỗi tiêu biểu (evidence/error_*.jpg — bấm để phóng to)</h3><div class="grid" style="padding:4px 0">${d.errors.map(fn => `<div class="card"><img src="/evidence/${fn}" onclick="zoom('/evidence/${fn}')" /><div class="meta"><span class="sid">evidence/${fn}</span></div></div>`).join('')}</div></div>`
    : '';
  g.innerHTML = `
    <div class="ev-box">
      <h3>1. Thành viên &amp; Cấu hình thử nghiệm (submission.json)</h3>
      <div><b>Thành viên:</b> TV1 Hoàng Trọng Trà (Data &amp; YOLO) · TV2 Dương Quốc Anh (CLIP &amp; Hybrid) · TV3 Hoàng Quốc Chung (QA) · TV4 Phùng Danh Khoa (Research &amp; Báo cáo)</div>
      <div style="margin-top:6px"><b>Mã nhóm (group_id):</b> ${d.group_id} &nbsp;|&nbsp; <b>Trạng thái:</b> ${d.status} &nbsp;|&nbsp; <b>Kho ảnh:</b> ${d.pool_count} ảnh COCO 2017 Val (khớp SHA-256) &nbsp;|&nbsp; <b>K:</b> ${d.k}</div>
      <div style="margin-top:6px"><b>Tình huống:</b> ${d.scenario}</div>
      <div style="margin-top:6px"><b>5 ảnh trùng giữa baseline &amp; proposed (cần đồng nhất verified):</b> <code>${d.overlap.join(', ')}</code></div>
    </div>
    <div class="ev-box">
      <h3>2. Kết quả định lượng Precision@K (tự đọc từ evidence/selected.csv)</h3>
      <table class="ev"><thead><tr><th>Phương pháp</th><th>Precision@10</th><th>Precision@20</th><th>Tiến độ chấm QA</th></tr></thead><tbody>${precRows}</tbody></table>
    </div>
    <div class="ev-box">
      <h3>3. Checklist tệp bằng chứng trong luồng hoạt động</h3>
      <table class="ev"><thead><tr><th>Đường dẫn tệp</th><th>Vai trò trong luồng</th><th>Trạng thái</th></tr></thead><tbody>${fileRows}</tbody></table>
    </div>
    ${errHtml}`;
}
function render(items, label, key) {
  document.getElementById('grid').className = 'grid';
  document.getElementById('explain').innerHTML = EXPLAINS[key] || '';
  document.getElementById('status').textContent = label + ' — Hiển thị ' + items.length + ' ảnh (bấm vào ảnh để phóng to).';
  const g = document.getElementById('grid');
  g.innerHTML = items.map(it => `
    <div class="card">
      <img src="/images/${it.filename}" loading="lazy" onclick="zoom('/images/${it.filename}')" />
      <div class="meta">
        <div><span class="rank">#${it.rank}</span><span class="sid">${it.sample_id}</span></div>
        ${it.score !== null && it.score !== undefined ? `<div class="score">Score: ${Number(it.score).toFixed(4)}</div>` : ''}
      </div>
    </div>`).join('');
}
function zoom(src) {
  document.getElementById('modal-img').src = src;
  document.getElementById('modal').style.display = 'flex';
}
async function loadMethod(m) {
  setActive('btn-' + m);
  document.getElementById('explain').innerHTML = EXPLAINS[m] || '';
  document.getElementById('status').textContent = 'Đang tải ' + m + '...';
  const res = await fetch('/api/method?name=' + encodeURIComponent(m));
  const data = await res.json();
  render(data.items, 'Phương pháp: ' + m.toUpperCase(), m);
}
async function runLiveSearch() {
  setActive(null);
  const p = document.getElementById('prompt').value.trim();
  const k = document.getElementById('topk').value;
  if (!p) return;
  document.getElementById('explain').innerHTML = EXPLAINS.live;
  document.getElementById('status').textContent = 'Đang tìm theo prompt: "' + p + '"...';
  const t0 = performance.now();
  const res = await fetch('/api/search?prompt=' + encodeURIComponent(p) + '&k=' + k);
  const data = await res.json();
  const ms = Math.round(performance.now() - t0);
  render(data.items, 'Live CLIP Search ("' + p + '") trong ' + ms + ' ms', 'live');
}
function usePrompt(text) {
  document.getElementById('prompt').value = text;
  runLiveSearch();
}
document.getElementById('prompt').addEventListener('keydown', e => { if (e.key === 'Enter') runLiveSearch(); });
loadMethod('baseline');
</script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path.startswith("/images/"):
            fname = Path(parsed.path).name
            fpath = IMAGES_DIR / fname
            if fpath.exists():
                raw = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(404)
            return

        if parsed.path.startswith("/evidence/"):
            fname = Path(parsed.path).name
            fpath = ROOT / "evidence" / fname
            if fpath.exists() and fpath.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                raw = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(404)
            return

        if parsed.path == "/api/method":
            qs = parse_qs(parsed.query)
            name = (qs.get("name") or ["baseline"])[0]
            score_map = {}
            if name == "baseline":
                scores_path = ROOT / "outputs" / "m2_clip" / "scores_clip.csv"
                if scores_path.exists():
                    with scores_path.open("r", encoding="utf-8-sig", newline="") as f:
                        for r in csv.DictReader(f):
                            score_map[r["sample_id"].strip()] = float(r["clip_score"])
                items = read_ranked_csv(ROOT / "outputs" / "m2_clip" / "baseline.csv", score_map)
            elif name == "proposed":
                items = read_ranked_csv(ROOT / "outputs" / "m1_yolo" / "proposed.csv")
            elif name == "hybrid":
                items = read_ranked_csv(ROOT / "outputs" / "m2_clip" / "hybrid.csv")
            else:
                items = []
            self._send_json({"method": name, "items": items})
            return

        if parsed.path == "/api/search":
            qs = parse_qs(parsed.query)
            prompt = (qs.get("prompt") or [""])[0].strip()
            k = int((qs.get("k") or ["20"])[0])
            items = live_search(prompt, k) if prompt else []
            self._send_json({"prompt": prompt, "items": items})
            return

        if parsed.path == "/api/evidence":
            sub = {}
            sub_path = ROOT / "submission.json"
            if sub_path.exists():
                sub = json.loads(sub_path.read_text(encoding="utf-8"))
            proto = sub.get("protocol", {})

            b_ids = [r["sample_id"] for r in read_ranked_csv(ROOT / "outputs" / "m2_clip" / "baseline.csv")]
            p_ids = [r["sample_id"] for r in read_ranked_csv(ROOT / "outputs" / "m1_yolo" / "proposed.csv")]
            overlap = sorted(set(b_ids) & set(p_ids))

            precision = {}
            sel_path = ROOT / "evidence" / "selected.csv"
            sel_rows = []
            if sel_path.exists():
                with sel_path.open("r", encoding="utf-8-sig", newline="") as f:
                    sel_rows = list(csv.DictReader(f))
            for m in ("baseline", "proposed"):
                m_rows = sorted([r for r in sel_rows if (r.get("method") or "").strip() == m], key=lambda x: int(x.get("rank", 999)))
                ver = [r for r in m_rows if (r.get("verified") or "").strip().lower() in ("true", "false")]
                t10 = [r for r in m_rows[:10] if (r.get("verified") or "").strip().lower() == "true"]
                t20 = [r for r in m_rows[:20] if (r.get("verified") or "").strip().lower() == "true"]
                v10 = [r for r in m_rows[:10] if (r.get("verified") or "").strip().lower() in ("true", "false")]
                v20 = [r for r in m_rows[:20] if (r.get("verified") or "").strip().lower() in ("true", "false")]
                precision[m] = {
                    "total": len(m_rows),
                    "verified_count": len(ver),
                    "p10_text": f"{len(t10)}/10 ({len(t10)*10}%)" if len(v10) == 10 else f"Đang chờ QA ({len(v10)}/10)",
                    "p20_text": f"{len(t20)}/20 ({len(t20)*5}%)" if len(v20) == 20 else f"Đang chờ QA ({len(v20)}/20)",
                }

            checks = [
                ("outputs/m1_yolo/manifest_raw.csv", "Danh sách 175 ảnh chuẩn & SHA-256 (TV1)"),
                ("outputs/m2_clip/scores_clip.csv", "Điểm CLIP của toàn bộ 175 ảnh (TV2)"),
                ("outputs/m2_clip/baseline.csv", "Top-20 Baseline CLIP bàn giao cho QA (TV2)"),
                ("outputs/m1_yolo/detections.json", "Tọa độ box person/car từ YOLOv8s (TV1)"),
                ("outputs/m1_yolo/proposed.csv", "Top-20 Proposed YOLO + 3 luật (TV1)"),
                ("outputs/m2_clip/hybrid.csv", "Top-20 mở rộng Hybrid Crop+CLIP (TV2)"),
                ("data_manifest.csv", "Hồ sơ bản quyền 16 cột chuẩn nộp bài (TV3)"),
                ("evidence/selected.csv", "Bảng chấm thủ công verified=true/false (TV3)"),
                ("submission.json", "Cấu hình protocol & trạng thái nộp bài (TV4)"),
            ]
            files_info = []
            for rel, role in checks:
                fp = ROOT / rel
                exists = fp.exists()
                rows_info = ""
                if exists:
                    if fp.suffix == ".csv":
                        with fp.open("r", encoding="utf-8-sig", newline="") as f:
                            rows_info = f"{max(0, sum(1 for _ in f) - 1)} dòng"
                    else:
                        rows_info = f"{fp.stat().st_size // 1024} KB"
                files_info.append({"path": rel, "role": role, "exists": exists, "rows": rows_info})

            error_imgs = sorted(
                p.name for p in (ROOT / "evidence").glob("error_*.*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            self._send_json({
                "group_id": sub.get("group_id") or "(chưa điền)",
                "status": sub.get("status") or "draft",
                "pool_count": len(STATE["items"]),
                "k": proto.get("k") or 20,
                "scenario": proto.get("scenario") or "A person is visible outside and near a car in a single image.",
                "overlap": overlap,
                "precision": precision,
                "files": files_info,
                "errors": error_imgs,
            })
            return

        self.send_error(404)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    init_clip_cache()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), DemoHandler)
    print("[SERVER] Mở trình duyệt tại: http://127.0.0.1:8000 (nhấn Ctrl+C để dừng)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Đã dừng web demo.")


if __name__ == "__main__":
    main()
