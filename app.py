# -*- coding: utf-8 -*-
"""
Hệ Thống Phân Loại Trạng Thái Mưa & Cảnh Báo Hạn Cực Ngắn (Radar Rainfall Nowcasting)
Tác giả: Nguyễn Huỳnh Lâm (MSSV: 2411841) — Khoa Khoa học Ứng dụng, ĐHBK ĐHQG-HCM
"""

from datetime import datetime, timedelta
import gc
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import cv2
import gdown
import numpy as np
import pandas as pd
import streamlit as st
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

torch.set_num_threads(2)

# Tương thích tham số độ rộng giữa Streamlit mới (>=1.50) và bản cũ hơn
_ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH_KW = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

# ==============================================================================
# CẤU HÌNH TRANG & HẰNG SỐ KHOA HỌC
# ==============================================================================
st.set_page_config(
    page_title="Dự Báo Mưa Radar Nhà Bè (Nowcasting AI)",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_CACHE_DIR = os.path.join(BASE_DIR, "models_cache")
COLAB_DRIVE_DIR = "/content/drive/MyDrive/Radar_Nowcasting_6M"
DATA_GZ_PATH = os.path.join(BASE_DIR, "data", "all_6m_labels.csv.gz")
DATA_CSV_PATH = os.path.join(BASE_DIR, "data", "Test_Set_6M.csv")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
SAMPLES_MANIFEST_PATH = os.path.join(SAMPLES_DIR, "samples_manifest.json")

RADAR_RGB_MEAN = [0.9613, 0.9801, 0.9149]
RADAR_RGB_STD = [0.1209, 0.0673, 0.2247]

CLASS_NAMES_VI = ["Không mưa", "Mưa nhỏ", "Mưa vừa", "Mưa to", "Mưa rất to"]
CLASS_NAMES_EN = ["Clear", "Light rain", "Moderate rain", "Heavy rain", "Very heavy rain"]
EN_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES_EN)}

CLASS_DESCRIPTIONS = [
    "Phản hồi radar rất thấp (< 30 dBZ): trời quang đãng hoặc chỉ có nhiễu nền yếu quanh trạm radar.",
    "Phản hồi yếu (30–40 dBZ): tương ứng cấp Mưa nhỏ trên vùng phủ sóng radar.",
    "Phản hồi trung bình (40–47.5 dBZ): tương ứng cấp Mưa vừa, cần theo dõi diễn biến mây đối lưu tiếp theo.",
    "Phản hồi mạnh (47.5–55 dBZ): tương ứng cấp Mưa to trên vùng phủ sóng radar.",
    "Phản hồi cực mạnh (≥ 55 dBZ): tương ứng cấp Mưa rất to, cần cảnh báo sớm cường độ đối lưu cao.",
]

MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "ConvNeXt-Base | T+2H": {
        "file_id": "1jqitJEGHEcTI_FnCqu2HtoZpF7t6mjw1",
        "filename": "best_convnext_base_2h.pth",
        "arch": "convnext_base.fb_in22k_ft_in1k",
        "horizon_col": "Label_2H",
        "dbz_col": "dBZ_2H",
        "horizon_label": "T+2H (Sau 2 giờ)",
        "summary": "Độ chính xác 86.82% (thô) và 87.54% (sau lọc mượt); bao phủ 100% nhóm ≥ Mưa to (R_under = 10.59%).",
    },
    "ConvNeXt-Small | T+1H": {
        "file_id": "1Qd1ZtiFSxjyb6vWEJwlFZevoU7OCqYo3",
        "filename": "best_convnext_small_1h.pth",
        "arch": "convnext_small.fb_in22k_ft_in1k",
        "horizon_col": "Label_1H",
        "dbz_col": "dBZ_1H",
        "horizon_label": "T+1H (Sau 1 giờ)",
        "summary": "Giảm 43% tham số so với Base; dự báo ngắn hạn T+1H đạt 85.87% Accuracy.",
    },
    "ConvNeXt-Small | T+2H": {
        "file_id": "1-lfc2jseTWuELR2JYqvhEy5UoKXJABf8",
        "filename": "best_convnext_small_2h.pth",
        "arch": "convnext_small.fb_in22k_ft_in1k",
        "horizon_col": "Label_2H",
        "dbz_col": "dBZ_2H",
        "horizon_label": "T+2H (Sau 2 giờ)",
        "summary": "Cân bằng hiệu năng/chi phí: 86.19% Accuracy (99.3% bản Base), giảm 43% tham số và 27.6% thời gian/epoch.",
    },
    "ConvNeXt-Small | T+3H": {
        "file_id": "1JX5v_xNmjkB8rhfGwHXZGfNN9An8a2Aq",
        "filename": "best_convnext_small_3h.pth",
        "arch": "convnext_small.fb_in22k_ft_in1k",
        "horizon_col": "Label_3H",
        "dbz_col": "dBZ_3H",
        "horizon_label": "T+3H (Sau 3 giờ)",
        "summary": "Dự báo mở rộng hạn T+3H đạt 81.08% Accuracy (bao phủ nhóm ≥ Mưa to đạt 96.5%).",
    },
}

SMOOTHING_WEIGHTS = (0.4, 0.3, 0.2, 0.1)  # Thứ tự từ mới nhất P(t) -> cũ nhất P(t-3)
MAX_SEQUENCE_FRAMES = 4
MAX_CONSECUTIVE_GAP_MINUTES = 15.0  # Ngưỡng tối đa giữa 2 lần quét liên tiếp của radar Nhà Bè

VAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=RADAR_RGB_MEAN, std=RADAR_RGB_STD),
    ]
)

# ==============================================================================
# CSS GIAO DIỆN HIỆN ĐẠI
# ==============================================================================
st.markdown(
    """
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%);
        color: white;
        padding: 22px 24px;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 20px;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.15);
    }
    .main-header h1 {
        color: white;
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0 0 6px 0;
    }
    .main-header p {
        font-size: 0.94rem;
        opacity: 0.92;
        margin: 0;
    }
    .badge-author {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 10px;
    }
    .result-box {
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
        border: 1px solid #e2e8f0;
        background: #f8fafc;
        height: 100%;
    }
    .result-box-pred {
        border-left: 6px solid #2563eb;
        background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 100%);
    }
    .result-box-gt {
        border-left: 6px solid #059669;
        background: linear-gradient(135deg, #ecfdf5 0%, #f8fafc 100%);
    }
    .result-box-neutral {
        border-left: 6px solid #64748b;
        background: #f8fafc;
    }
    .box-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #475569;
        margin-bottom: 6px;
    }
    .box-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0 0 6px 0;
    }
    .box-sub {
        font-size: 0.88rem;
        color: #334155;
        margin: 0;
    }
    .alert-strip {
        padding: 12px 18px;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 18px;
    }
    .alert-danger {
        background-color: #fef2f2;
        color: #991b1b;
        border: 1.5px solid #ef4444;
    }
    .alert-warning {
        background-color: #fffbeb;
        color: #92400e;
        border: 1.5px solid #f59e0b;
    }
    .alert-safe {
        background-color: #ecfdf5;
        color: #065f46;
        border: 1.5px solid #10b981;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# CÁC HÀM TIỆN ÍCH: GRAD-CAM, LỌC MƯỢT, TẢI MÔ HÌNH & TRA CỨU THỰC TẾ
# ==============================================================================
def compute_convnext_gradcam(model: torch.nn.Module, tensor_in: torch.Tensor, class_idx: int) -> np.ndarray:
    """Trích xuất bản đồ nhiệt Grad-CAM và gỡ hook ngay sau khi tính để tránh giữ RAM."""
    features = []
    gradients = []
    target_layer = model.stages[-1].blocks[-1]

    def _fwd(_m, _inp, out):
        features.append(out)

    def _bwd(_m, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h_f = target_layer.register_forward_hook(_fwd)
    h_b = target_layer.register_full_backward_hook(_bwd)
    try:
        model.zero_grad(set_to_none=True)
        output = model(tensor_in)
        score = output[0, class_idx]
        score.backward()

        feat = features[0]
        grad = gradients[0]
        weights = torch.mean(grad, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * feat, dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()
    finally:
        h_f.remove()
        h_b.remove()
        model.zero_grad(set_to_none=True)

    cmin, cmax = float(cam_np.min()), float(cam_np.max())
    if cmax > cmin:
        return (cam_np - cmin) / (cmax - cmin)
    return np.zeros_like(cam_np)


def apply_temporal_smoothing(probs_oldest_to_newest: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Áp dụng bộ lọc mượt xác suất có trọng số suy giảm theo thời gian + Fallback."""
    recent = probs_oldest_to_newest[-len(SMOOTHING_WEIGHTS) :][::-1]  # [t, t-1, t-2, t-3]
    raw_w = np.array(SMOOTHING_WEIGHTS[: len(recent)], dtype=np.float64)
    norm_w = raw_w / raw_w.sum()
    mat = np.stack(recent, axis=0)
    smoothed = np.sum(norm_w[:, None] * mat, axis=0)
    smoothed = smoothed / smoothed.sum()
    return smoothed, norm_w


def extract_radar_stem(filename: str) -> str:
    """Chuẩn hóa tên file về dạng mã quét NHBYYMMDDHHMMSS nếu khớp."""
    m = re.search(r"(NHB\d{12})", filename.upper())
    if m:
        return m.group(1)
    return os.path.splitext(os.path.basename(filename))[0]


def parse_stem_datetime(stem: str) -> Optional[datetime]:
    """Trích xuất đối tượng datetime từ mã quét NHBYYMMDDHHMMSS."""
    m = re.match(r"^NHB(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})$", stem)
    if not m:
        return None
    yy, mm, dd, hh, mi, ss = (int(x) for x in m.groups())
    try:
        return datetime(2000 + yy, mm, dd, hh, mi, ss)
    except ValueError:
        return None


def format_stem_datetime(stem: str) -> str:
    dt = parse_stem_datetime(stem)
    return dt.strftime("%Y-%m-%d %H:%M:%S") if dt is not None else stem


def format_utc_and_vn(dt_str: str, dt_obj: Optional[datetime] = None) -> str:
    """Hiển thị rõ cả giờ quét UTC gốc lẫn giờ địa phương Việt Nam (UTC+7)."""
    dt = dt_obj
    if dt is None and dt_str:
        try:
            dt = datetime.strptime(dt_str.strip(), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            dt = None
    if dt is None:
        return dt_str
    dt_vn = dt + timedelta(hours=7)
    return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} UTC ({dt_vn.strftime('%H:%M:%S')} VN)"


def validate_uploaded_sequence(frames: List[dict]) -> Optional[str]:
    """
    Kiểm tra 2 ràng buộc đầu vào khi người dùng tải nhiều ảnh:
    1. Số lượng tối đa 4 ảnh.
    2. Khi tải >= 2 ảnh, các ảnh phải có dấu thời gian hợp lệ, không trùng lặp và liên tiếp nhau (<= 15 phút/bước).
    """
    if len(frames) > MAX_SEQUENCE_FRAMES:
        return (
            f"Vượt quá số lượng cho phép: Hệ thống chỉ nhận tối đa **{MAX_SEQUENCE_FRAMES} ảnh** "
            f"(1 ảnh hiện tại và tối đa 3 ảnh liền trước), nhưng đang có **{len(frames)} ảnh**. "
            "Vui lòng bỏ bớt ảnh ở thanh bên trái."
        )
    if len(frames) < 2:
        return None

    missing_ts = [fr["stem"] for fr in frames if fr["dt_obj"] is None]
    if missing_ts:
        return (
            f"Không thể xác định dấu thời gian quét chuẩn `NHBYYMMDDHHMMSS` cho: `{', '.join(missing_ts)}`. "
            "Chế độ lọc mượt nhiều ảnh yêu cầu tên file đúng chuẩn thời gian trạm Nhà Bè (nếu dự đoán đơn ảnh, vui lòng chỉ tải 1 ảnh)."
        )

    gap_errors = []
    for prev_fr, curr_fr in zip(frames[:-1], frames[1:]):
        diff_mins = (curr_fr["dt_obj"] - prev_fr["dt_obj"]).total_seconds() / 60.0
        if diff_mins <= 0:
            gap_errors.append(f"`{prev_fr['stem']}` và `{curr_fr['stem']}` bị trùng thời điểm.")
        elif diff_mins > MAX_CONSECUTIVE_GAP_MINUTES:
            gap_errors.append(
                f"`{prev_fr['datetime']}` → `{curr_fr['datetime']}`: cách nhau **{diff_mins:.1f} phút** "
                f"(vượt ngưỡng liên tiếp ≤ {int(MAX_CONSECUTIVE_GAP_MINUTES)} phút)"
            )

    if gap_errors:
        details = "\n".join(f"- {e}" for e in gap_errors)
        return (
            "**Chuỗi ảnh tải lên KHÔNG liên tiếp theo thời gian!**\n\n"
            f"{details}\n\n"
            "Bộ lọc mượt chỉ áp dụng cho chuỗi 2–4 lượt quét liên tiếp. "
            "Vui lòng chọn lại các ảnh quét liên tục, hoặc chỉ tải **1 ảnh** nếu muốn dự đoán tức thời."
        )
    return None


@st.cache_data
def load_ground_truth_df() -> pd.DataFrame:
    """Nạp bảng tra cứu nhãn thực tế cho toàn bộ 52.579 mẫu 6 tháng (hoặc Test_Set_6M.csv)."""
    if os.path.exists(DATA_GZ_PATH):
        df = pd.read_csv(DATA_GZ_PATH, compression="gzip")
    elif os.path.exists(DATA_CSV_PATH):
        df = pd.read_csv(DATA_CSV_PATH)
        df["stem"] = df["File_Name"].astype(str).apply(extract_radar_stem)
        df["Split"] = "Test"
    else:
        return pd.DataFrame()
    return df.drop_duplicates(subset=["stem"]).set_index("stem")


def lookup_ground_truth(gt_df: pd.DataFrame, stem: str) -> Optional[dict]:
    if gt_df.empty or stem not in gt_df.index:
        return None
    row = gt_df.loc[stem]
    return {
        "Datetime": str(row["Datetime"]),
        "dBZ_0H": float(row["dBZ_0H"]),
        "Label_1H": str(row["Label_1H"]),
        "dBZ_1H": float(row["dBZ_1H"]),
        "Label_2H": str(row["Label_2H"]),
        "dBZ_2H": float(row["dBZ_2H"]),
        "Label_3H": str(row["Label_3H"]),
        "dBZ_3H": float(row["dBZ_3H"]),
        "Split": str(row["Split"]) if "Split" in row else "Test",
    }


@st.cache_data
def load_samples_manifest() -> List[dict]:
    if not os.path.exists(SAMPLES_MANIFEST_PATH):
        return []
    with open(SAMPLES_MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_checkpoint_path(cfg: dict) -> str:
    """Tìm trọng số cục bộ/Colab hoặc tự động tải từ Google Drive về models_cache/."""
    filename = cfg["filename"]
    local_candidates = [
        os.path.join(MODELS_CACHE_DIR, filename),
        os.path.join(BASE_DIR, filename),
        os.path.join(COLAB_DRIVE_DIR, filename),
    ]
    for path in local_candidates:
        if os.path.exists(path) and os.path.getsize(path) > 10_000_000:
            return path

    os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
    # Dọn các file .pth cũ trong models_cache/ để tránh đầy bộ nhớ container trên Cloud
    for old_f in os.listdir(MODELS_CACHE_DIR):
        if old_f.endswith(".pth") and old_f != filename:
            try:
                os.remove(os.path.join(MODELS_CACHE_DIR, old_f))
            except OSError:
                pass

    target_path = os.path.join(MODELS_CACHE_DIR, filename)
    gdown.download(id=cfg["file_id"], output=target_path, quiet=False)

    if not os.path.exists(target_path) or os.path.getsize(target_path) < 10_000_000:
        if os.path.exists(target_path):
            os.remove(target_path)
        raise RuntimeError(
            "Không thể tải file trọng số từ Google Drive (có thể link bị giới hạn lượt tải tạm thời). "
            "Vui lòng thử lại sau ít phút."
        )
    return target_path


@st.cache_resource
def _get_model_holder() -> Dict[str, object]:
    """Giữ đúng 1 mô hình duy nhất trong RAM để tránh tràn bộ nhớ khi đổi mô hình."""
    return {"key": None, "model": None, "device": None}


def get_active_model(model_key: str):
    """Giải phóng mô hình cũ trước khi nạp mô hình mới (tránh đỉnh OOM gấp đôi RAM)."""
    holder = _get_model_holder()
    if holder["key"] == model_key and holder["model"] is not None:
        return holder["model"], holder["device"]

    holder["key"] = None
    holder["model"] = None
    holder["device"] = None
    gc.collect()

    cfg = MODEL_REGISTRY[model_key]
    ckpt_path = resolve_checkpoint_path(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = timm.create_model(cfg["arch"], pretrained=False, in_chans=3, num_classes=5).to(device)
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

    model.load_state_dict(ckpt)
    del ckpt
    gc.collect()
    model.eval()

    holder["key"] = model_key
    holder["model"] = model
    holder["device"] = device
    return model, device


def predict_single_image(model, device, pil_img: Image.Image) -> np.ndarray:
    img_224 = pil_img.convert("RGB").resize((224, 224))
    tensor_in = VAL_TRANSFORM(img_224).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor_in)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    return probs


# ==============================================================================
# BANNER TIÊU ĐỀ
# ==============================================================================
st.markdown(
    """
<div class="main-header">
    <h1>🌦️ HỆ THỐNG DỰ BÁO TRẠNG THÁI MƯA & CẢNH BÁO HẠN CỰC NGẮN</h1>
    <p>Phân Loại Ảnh Radar Thời Tiết Nhà Bè Bằng ConvNeXt • Bộ Lọc Mượt Xác Suất • Giải Thích AI Grad-CAM</p>
    <div class="badge-author">Nguyễn Huỳnh Lâm • MSSV: 2411841 • Khoa Khoa học Ứng dụng, ĐHBK ĐHQG-HCM</div>
</div>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# SIDEBAR ĐIỀU KHIỂN
# ==============================================================================
st.sidebar.header("⚙️ BẢNG ĐIỀU KHIỂN")

selected_model_key = st.sidebar.selectbox(
    "1. Chọn Mô Hình & Khung Giờ Dự Báo:",
    list(MODEL_REGISTRY.keys()),
    index=0,
)
model_cfg = MODEL_REGISTRY[selected_model_key]
st.sidebar.caption(f"ℹ️ {model_cfg['summary']}")

use_smoothing = st.sidebar.checkbox(
    "Bật Bộ lọc mượt xác suất theo thời gian",
    value=True,
    help="Tính trung bình có trọng số suy giảm qua chuỗi tối đa 4 ảnh liên tiếp: 0.4·P(t) + 0.3·P(t-1) + 0.2·P(t-2) + 0.1·P(t-3).",
)

st.sidebar.markdown("---")
st.sidebar.subheader("2. Chọn Nguồn Ảnh Radar Đầu Vào")

samples_manifest = load_samples_manifest()
gt_df = load_ground_truth_df()

input_mode = st.sidebar.radio(
    "Chế độ nhập liệu:",
    ["Bộ Ca Mẫu (Sẵn 4 khung liên tiếp)", "Tải Ảnh Từ Máy Tính (1–4 ảnh)"],
)

frames_data: List[dict] = []  # Mỗi phần tử: {image, stem, datetime, dt_obj}
selected_case_meta: Optional[dict] = None
upload_validation_error: Optional[str] = None

if input_mode == "Bộ Ca Mẫu (Sẵn 4 khung liên tiếp)":
    if not samples_manifest:
        st.sidebar.error("Không tìm thấy thư mục samples/samples_manifest.json.")
    else:
        case_titles = [c["title"] for c in samples_manifest]
        chosen_title = st.sidebar.selectbox("Chọn ca thời tiết kiểm thử:", case_titles)
        selected_case_meta = next(c for c in samples_manifest if c["title"] == chosen_title)
        st.sidebar.caption(f"📝 {selected_case_meta['description']}")

        case_dir = os.path.join(SAMPLES_DIR, selected_case_meta["case_id"])
        for fr in selected_case_meta["frames"]:
            fpath = os.path.join(case_dir, fr["filename"])
            if os.path.exists(fpath):
                frames_data.append(
                    {
                        "image": Image.open(fpath).convert("RGB"),
                        "stem": fr["stem"],
                        "datetime": fr["datetime"],
                        "dt_obj": parse_stem_datetime(fr["stem"]),
                    }
                )
else:
    uploaded_files = st.sidebar.file_uploader(
        "Tải 1 ảnh (hoặc chọn 2–4 ảnh liên tiếp cách nhau ≤ 15 phút):",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        if len(uploaded_files) > MAX_SEQUENCE_FRAMES:
            upload_validation_error = (
                f"Vượt quá số lượng cho phép: Hệ thống chỉ nhận tối đa **{MAX_SEQUENCE_FRAMES} ảnh** "
                f"(1 ảnh hiện tại + tối đa 3 ảnh liền trước), nhưng đang có **{len(uploaded_files)} ảnh**. "
                "Vui lòng bỏ bớt ảnh ở thanh bên trái."
            )
        else:
            # Sắp xếp tăng dần theo dấu thời gian quét để ảnh mới nhất nằm cuối
            raw_frames = []
            for uf in uploaded_files:
                stem = extract_radar_stem(uf.name)
                found_gt = lookup_ground_truth(gt_df, stem)
                dt_str = found_gt["Datetime"] if found_gt is not None else format_stem_datetime(stem)
                dt_obj = parse_stem_datetime(stem)
                if dt_obj is None and found_gt is not None:
                    try:
                        dt_obj = datetime.strptime(found_gt["Datetime"], "%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        dt_obj = None
                raw_frames.append(
                    {
                        "image": Image.open(uf).convert("RGB"),
                        "stem": stem,
                        "datetime": dt_str,
                        "dt_obj": dt_obj,
                        "sort_key": dt_obj.isoformat() if dt_obj is not None else uf.name,
                    }
                )
            frames_data = sorted(raw_frames, key=lambda x: x["sort_key"])
            upload_validation_error = validate_uploaded_sequence(frames_data)
            if upload_validation_error:
                st.sidebar.error("Dữ liệu tải lên chưa hợp lệ. Xem chi tiết ở màn hình chính.")


# ==============================================================================
# NỘI DUNG CHÍNH
# ==============================================================================
if upload_validation_error:
    st.error(f"🚫 {upload_validation_error}")
    st.stop()

if not frames_data:
    st.info("👈 Vui lòng chọn một **Ca Mẫu** hoặc **Tải Ảnh Radar** ở thanh bên trái để bắt đầu dự báo!")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
        <div class="metric-card">
            <h4>🧠 Mô Hình & Dữ Liệu 6 Tháng</h4>
            <p style="font-size: 1.35rem; font-weight: 800; color: #1e40af;">52.579 Mẫu Radar</p>
            <p style="font-size: 0.85rem; color: #64748b;">ConvNeXt-Base & Small kết hợp Focal Loss trên dữ liệu Nhà Bè (05–10/2025)</p>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
        <div class="metric-card">
            <h4>Lọc Mượt Xác Suất</h4>
            <p style="font-size: 1.35rem; font-weight: 800; color: #059669;">87.54% Accuracy</p>
            <p style="font-size: 0.85rem; color: #64748b;">Triệt tiêu 26.8% rung lắc nhãn (Flip Rate 32.99% → 24.16%)</p>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
        <div class="metric-card">
            <h4>🛡️ Bao Phủ Nhóm Nguy Hiểm</h4>
            <p style="font-size: 1.35rem; font-weight: 800; color: #dc2626;">100% (34/34 Ca)</p>
            <p style="font-size: 0.85rem; color: #64748b;">Cả 34/34 ca Mưa rất to được xếp vào nhóm ≥ Mưa to; lọc mượt giảm R_under còn 10.59%</p>
        </div>
        """,
            unsafe_allow_html=True,
        )
else:
    try:
        with st.spinner(f"Đang nạp mô hình {model_cfg['filename']} (lần đầu tải từ Drive có thể mất ~15–30 giây)..."):
            model, device = get_active_model(selected_model_key)
    except Exception as exc:
        st.error(f"⚠️ Lỗi nạp mô hình: {exc}")
        st.stop()

    # Suy diễn qua tất cả các khung ảnh có sẵn (1..4 khung)
    frame_probs_list: List[np.ndarray] = []
    for fr in frames_data:
        p = predict_single_image(model, device, fr["image"])
        frame_probs_list.append(p)

    probs_raw_target = frame_probs_list[-1]
    smoothing_applied = use_smoothing and len(frame_probs_list) >= 2

    if smoothing_applied:
        probs_final, used_weights = apply_temporal_smoothing(frame_probs_list)
    else:
        probs_final = probs_raw_target
        used_weights = np.array([1.0])

    pred_idx = int(np.argmax(probs_final))
    pred_vi = CLASS_NAMES_VI[pred_idx]
    pred_conf = float(probs_final[pred_idx] * 100.0)

    target_frame = frames_data[-1]
    target_stem = target_frame["stem"]

    # Tra cứu Kết quả thực tế (Ground Truth) khớp đúng hạn T+1H / T+2H / T+3H của mô hình đang chọn
    gt_record = None
    gt_split_label = "Tập Test độc lập"
    if selected_case_meta is not None:
        gt_record = selected_case_meta["ground_truth"]
    else:
        gt_record = lookup_ground_truth(gt_df, target_stem)
        if gt_record is not None:
            split_map = {"Test": "Tập Test độc lập", "Val": "Tập Validation", "Train": "Tập Train"}
            gt_split_label = split_map.get(gt_record.get("Split", "Test"), "Dữ liệu 6 tháng")

    gt_idx: Optional[int] = None
    gt_vi: Optional[str] = None
    gt_dbz: Optional[float] = None
    if gt_record is not None:
        gt_en = gt_record[model_cfg["horizon_col"]]
        gt_dbz = gt_record[model_cfg["dbz_col"]]
        if gt_en in EN_TO_IDX:
            gt_idx = EN_TO_IDX[gt_en]
            gt_vi = CLASS_NAMES_VI[gt_idx]

    # --------------------------------------------------------------------------
    # TẦNG 1: [AI DỰ BÁO]  |  [KẾT QUẢ THỰC TẾ]
    # --------------------------------------------------------------------------
    col_pred, col_gt = st.columns(2)

    with col_pred:
        mode_tag = (
            f"Đã áp dụng Lọc mượt {len(frame_probs_list)} khung"
            if smoothing_applied
            else "Suy diễn đơn ảnh tức thời (Raw)"
        )
        st.markdown(
            f"""
        <div class="result-box result-box-pred">
            <div class="box-kicker">🤖 AI Dự Báo • Hạn {model_cfg['horizon_label']}</div>
            <div class="box-value">{pred_vi} ({pred_conf:.1f}%)</div>
            <p class="box-sub"><b>Chế độ:</b> {mode_tag}<br><i>{CLASS_DESCRIPTIONS[pred_idx]}</i></p>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col_gt:
        target_time_label = format_utc_and_vn(target_frame["datetime"], target_frame["dt_obj"])
        if gt_idx is not None and gt_vi is not None:
            diff = abs(pred_idx - gt_idx)
            if diff == 0:
                verdict_html = "<span style='color:#059669; font-weight:700;'>✅ DỰ ĐOÁN CHÍNH XÁC</span>"
                box_cls = "result-box-gt"
            elif pred_idx < gt_idx:
                color = "#dc2626" if diff >= 2 else "#d97706"
                verdict_html = f"<span style='color:{color}; font-weight:700;'>⚠️ Under-prediction — Thấp hơn thực tế {diff} cấp độ</span>"
                box_cls = "result-box-neutral"
            else:
                color = "#dc2626" if diff >= 2 else "#d97706"
                verdict_html = f"<span style='color:{color}; font-weight:700;'>⚠️ Over-prediction — Cao hơn thực tế {diff} cấp độ</span>"
                box_cls = "result-box-neutral"

            st.markdown(
                f"""
            <div class="result-box {box_cls}">
                <div class="box-kicker">🎯 Kết Quả Thực Tế ({gt_split_label})</div>
                <div class="box-value">{gt_vi} ({gt_dbz:.2f} dBZ)</div>
                <p class="box-sub"><b>Đánh giá:</b> {verdict_html}<br>Mã quét mục tiêu: <code>{target_stem}</code> • {target_time_label}</p>
            </div>
            """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
            <div class="result-box result-box-neutral">
                <div class="box-kicker">🎯 Kết Quả Thực Tế</div>
                <div class="box-value" style="font-size:1.25rem;">Chưa có nhãn đối chiếu</div>
                <p class="box-sub">Ảnh tải lên (<code>{target_stem}</code> • {target_time_label}) không nằm trong bộ dữ liệu 52.579 mẫu có nhãn đối chiếu.</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

    # Dải cảnh báo an toàn ngắn gọn dưới Tầng 1
    if pred_idx >= 3:
        st.markdown(
            f"""<div class="alert-strip alert-danger">🚨 CẢNH BÁO PHẢN HỒI MẠNH ({pred_vi.upper()} sau {model_cfg['horizon_label']}): Khuyến nghị theo dõi sát diễn biến mây đối lưu và cảnh báo mưa lớn diện rộng.</div>""",
            unsafe_allow_html=True,
        )
    elif pred_idx == 2:
        st.markdown(
            f"""<div class="alert-strip alert-warning">⚠️ LƯU Ý THỜI TIẾT ({pred_vi.upper()} sau {model_cfg['horizon_label']}): Có mây gây mưa trung bình, cần lưu ý an toàn khi di chuyển.</div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""<div class="alert-strip alert-safe">✅ THỜI TIẾT AN TOÀN ({pred_vi.upper()} sau {model_cfg['horizon_label']}): Chưa ghi nhận phản hồi đối lưu cường độ mạnh.</div>""",
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------------------------
    # TẦNG 2: [ẢNH RADAR ĐẦU VÀO]  |  [CHI TIẾT % DỰ ĐOÁN 5 CẤP ĐỘ]
    # --------------------------------------------------------------------------
    col_img, col_prob = st.columns([1, 1.15])

    with col_img:
        st.subheader("🖼️ Ảnh Radar Đầu Vào (Thời điểm t)")
        img_224 = target_frame["image"].resize((224, 224))
        st.image(
            img_224,
            caption=f"Trạm Nhà Bè • {target_stem} • {target_time_label}",
            **STRETCH_KW,
        )

    with col_prob:
        st.subheader("📊 Chi Tiết % Dự Đoán Qua 5 Cấp Độ Mưa")
        prob_df = pd.DataFrame(
            {
                "Cấp độ mưa": CLASS_NAMES_VI,
                "Xác suất (%)": [round(float(p * 100.0), 2) for p in probs_final],
            }
        )
        st.bar_chart(prob_df.set_index("Cấp độ mưa"), color="#2563eb", **STRETCH_KW)

        for cname, pval in zip(CLASS_NAMES_VI, probs_final):
            c_txt, c_bar = st.columns([1.2, 2.3])
            with c_txt:
                st.write(f"**{cname}:** `{pval * 100:.2f}%`")
            with c_bar:
                st.progress(float(pval))

    # --------------------------------------------------------------------------
    # TẦNG 3: 2 TAB CHUYÊN SÂU [GRAD-CAM XAI]  |  [BỘ LỌC MƯỢT XÁC SUẤT]
    # --------------------------------------------------------------------------
    st.markdown("---")
    tab_xai, tab_smooth = st.tabs(
        ["Giải Thích AI (Grad-CAM XAI)", "Bộ Lọc Mượt Xác Suất (Temporal Smoothing)"]
    )

    with tab_xai:
        tensor_target = VAL_TRANSFORM(img_224).unsqueeze(0).to(device)
        cam_map = compute_convnext_gradcam(model, tensor_target, pred_idx)

        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_float = np.array(img_224, dtype=np.float32) / 255.0
        overlay_img = np.clip(0.55 * img_float + 0.45 * heatmap_rgb, 0.0, 1.0)

        gx1, gx2, gx3 = st.columns(3)
        with gx1:
            st.image(img_224, caption="1. Ảnh Radar Gốc (224×224 RGB)", **STRETCH_KW)
        with gx2:
            st.image(heatmap_rgb, caption="2. Bản Đồ Nhiệt Grad-CAM (Đỏ: chú ý cao)", **STRETCH_KW)
        with gx3:
            st.image(
                overlay_img,
                caption=f"3. Phủ Nhiệt Xác Minh Vùng Mây Dông ({pred_vi})",
                **STRETCH_KW,
            )

        st.info(
            "💡 **Ý nghĩa khoa học (XAI):** Grad-CAM trích xuất gradient tại tầng đặc trưng cuối `stages[-1].blocks[-1]` của ConvNeXt. "
            "Vùng màu đỏ/cam thường tập trung vào các lõi phản hồi cao thay vì nền trắng biên ảnh, cung cấp bằng chứng định tính bước đầu hỗ trợ đối chiếu cơ sở vật lý khí tượng."
        )

    with tab_smooth:
        st.markdown(
            r"""
        **Thuật toán Hậu xử lý Chuỗi Thời gian (Post-hoc Temporal Probabilistic Smoothing):**  
        Giữ nguyên kiến trúc phân loại đơn ảnh lúc huấn luyện để tận dụng trọng số ImageNet-22K và tránh phụ thuộc cứng đủ khung khi thiếu dữ liệu;
        ở bước suy diễn, kết hợp xác suất Softmax từ tối đa 4 lần quét liên tiếp:
        $$P_{\text{smooth}}(t) = 0.4 \cdot P(t) + 0.3 \cdot P(t-1) + 0.2 \cdot P(t-2) + 0.1 \cdot P(t-3)$$
        """
        )

        if len(frames_data) < 2:
            st.warning(
                "ℹ️ Hiện tại chỉ có **1 ảnh đầu vào** nên hệ thống tự kích hoạt cơ chế **Fallback (dự đoán đơn ảnh)**. "
                "Để chạy Lọc mượt thực tế qua 4 khung thời gian, hãy chọn **Bộ Ca Mẫu** hoặc tải cùng lúc **2–4 ảnh liên tiếp** ở thanh bên trái!"
            )
        else:
            if not use_smoothing:
                st.info("Công tắc **Bật Bộ lọc mượt xác suất** ở thanh bên trái đang TẮT — bên dưới là bảng đối chiếu để quan sát sự khác biệt nếu kích hoạt lọc mượt.")

            # Hiển thị chuỗi các khung ảnh đã dùng
            st.markdown(f"**Chuỗi {len(frames_data)} khung radar liên tiếp đã nạp (từ cũ nhất → mới nhất t):**")
            seq_cols = st.columns(len(frames_data))
            # Trọng số tương ứng từ cũ -> mới
            used_w_oldest_first = used_weights[::-1] if smoothing_applied else [0.0] * (len(frames_data) - 1) + [1.0]

            for i, (col_s, fr, p_fr, w_val) in enumerate(
                zip(seq_cols, frames_data, frame_probs_list, used_w_oldest_first)
            ):
                step_label = "t (Mục tiêu)" if i == len(frames_data) - 1 else f"t-{len(frames_data) - 1 - i}"
                fr_pred_idx = int(np.argmax(p_fr))
                fr_time_str = format_utc_and_vn(fr["datetime"], fr.get("dt_obj"))
                short_time = fr_time_str[11:] if len(fr_time_str) > 11 else fr_time_str
                with col_s:
                    st.image(
                        fr["image"].resize((224, 224)),
                        caption=f"[{step_label}] {short_time}\nThô: {CLASS_NAMES_VI[fr_pred_idx]} ({p_fr[fr_pred_idx]*100:.1f}%)\nTrọng số: {w_val:.2f}",
                        **STRETCH_KW,
                    )

            # Bảng so sánh Trước lọc (Raw t) vs Sau lọc (Smoothed)
            smoothed_preview, _ = apply_temporal_smoothing(frame_probs_list)
            raw_pred_idx = int(np.argmax(probs_raw_target))
            sm_pred_idx = int(np.argmax(smoothed_preview))

            comp_df = pd.DataFrame(
                {
                    "Cấp độ mưa": CLASS_NAMES_VI,
                    "Dự đoán Thô P_raw(t) (%)": [round(float(x * 100), 2) for x in probs_raw_target],
                    "Sau Lọc Mượt P_smooth(t) (%)": [round(float(x * 100), 2) for x in smoothed_preview],
                }
            )
            st.markdown("**So sánh phân bố xác suất Trước và Sau khi Lọc mượt:**")
            st.dataframe(comp_df, **STRETCH_KW, hide_index=True)

            if raw_pred_idx != sm_pred_idx:
                st.success(
                    f"🌟 **Bộ lọc mượt đã ổn định lại nhãn dự báo!** Thô: `{CLASS_NAMES_VI[raw_pred_idx]}` → Sau lọc: `{CLASS_NAMES_VI[sm_pred_idx]}`."
                )
            else:
                st.success(
                    f"✅ **Dự báo đồng nhất & ổn định:** Cả dự đoán thô và sau lọc mượt đều chốt `{CLASS_NAMES_VI[sm_pred_idx]}` "
                    f"(độ tin cậy sau lọc: `{smoothed_preview[sm_pred_idx]*100:.2f}%`)."
                )
