# -*- coding: utf-8 -*-
"""
Temporal Probabilistic Smoothing (Post-hoc Post-processing)
Đóng góp khoa học của Nguyễn Huỳnh Lâm (MSSV: 2411841) — ĐHBK ĐHQG-HCM.

Ý tưởng:
    Thay vì ghép 4 ảnh vào đầu vào lúc huấn luyện (dễ quá khớp và tê liệt khi thiếu khung),
    thuật toán giữ nguyên mô hình phân loại đơn ảnh và áp dụng cửa sổ trượt trung bình
    xác suất có trọng số suy giảm theo thời gian ở bước hậu xử lý:
        P_smooth(t) = 0.4 * P(t) + 0.3 * P(t-1) + 0.2 * P(t-2) + 0.1 * P(t-3)
    Kết hợp cơ chế thích ứng Fallback khi chuỗi quá khứ bị gián đoạn (< 4 khung).
"""

from typing import Sequence, Tuple
import numpy as np

DEFAULT_WEIGHTS = (0.4, 0.3, 0.2, 0.1)  # Thứ tự từ mới nhất P(t) -> cũ nhất P(t-3)


def apply_temporal_smoothing(
    prob_sequence_oldest_to_newest: Sequence[np.ndarray],
    weights: Tuple[float, ...] = DEFAULT_WEIGHTS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính vector xác suất sau lọc mượt từ chuỗi 1..4 vector Softmax theo thứ tự thời gian tăng dần.

    Args:
        prob_sequence_oldest_to_newest: Danh sách [P(t-k), ..., P(t)], mỗi phần tử shape (C,).
        weights: Trọng số suy giảm từ hiện tại t về quá khứ (mặc định 0.4, 0.3, 0.2, 0.1).

    Returns:
        (probs_smooth, used_weights):
            - probs_smooth: Vector xác suất đã chuẩn hóa tổng bằng 1.0.
            - used_weights: Trọng số thực tế đã dùng (tự chuẩn hóa theo cơ chế Fallback).
    """
    if not prob_sequence_oldest_to_newest:
        raise ValueError("Chuỗi xác suất đầu vào không được rỗng.")

    recent = list(prob_sequence_oldest_to_newest)[-len(weights) :]
    # Đảo ngược để khớp thứ tự [t, t-1, t-2, t-3]
    recent_newest_first = recent[::-1]
    raw_w = np.array(weights[: len(recent_newest_first)], dtype=np.float64)
    norm_w = raw_w / raw_w.sum()

    probs_matrix = np.stack([np.asarray(p, dtype=np.float64) for p in recent_newest_first], axis=0)
    probs_smooth = np.sum(norm_w[:, None] * probs_matrix, axis=0)
    probs_smooth = probs_smooth / np.sum(probs_smooth)
    return probs_smooth, norm_w


def compute_flip_rate(predicted_labels: Sequence[int]) -> float:
    """
    Tính tỷ lệ rung lắc nhãn (Label Flip Rate %) giữa các khung quét radar liên tiếp.
    Flip Rate = (số lần nhãn thay đổi giữa t-1 và t) / (N - 1) * 100.
    """
    if len(predicted_labels) < 2:
        return 0.0
    arr = np.asarray(predicted_labels)
    flips = np.sum(arr[1:] != arr[:-1])
    return float(flips / (len(arr) - 1) * 100.0)
