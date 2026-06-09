import cv2
import numpy as np


def binarize_black_white(img_bgr_or_gray, threshold=127):
    """
    Nhị phân hóa ảnh:
    - pixel <= threshold -> 0
    - pixel >  threshold -> 255

    Input: ảnh BGR hoặc grayscale (numpy array)
    Output: ảnh nhị phân uint8 chỉ có 0 và 255
    """
    if len(img_bgr_or_gray.shape) == 3:
        gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr_or_gray.copy()

    _, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return bw


def remove_border_frame(bw: np.ndarray, border_pad: int = 0) -> np.ndarray:
    """
    Xóa các thành phần màu đen dính vào viền ảnh (khung ảnh scan).

    Cách làm:
    - Đảo ảnh để đối tượng đen thành trắng.
    - Tìm connected components.
    - Component nào chạm biên thì xóa.

    Args:
        bw: ảnh nhị phân (0/255)
        border_pad: mở rộng vùng biên thêm N pixel để bắt viền dễ hơn.

    Returns:
        Ảnh nhị phân đã xóa viền khung.
    """
    if bw.ndim != 2:
        raise ValueError("remove_border_frame cần ảnh grayscale nhị phân 2D")

    inv = 255 - bw
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

    height, width = bw.shape

    top = min(max(border_pad, 0), height - 1)
    left = min(max(border_pad, 0), width - 1)
    bottom = max(0, height - 1 - border_pad)
    right = max(0, width - 1 - border_pad)

    border_labels = set()

    border_labels.update(np.unique(labels[0:top + 1, :]).tolist())
    border_labels.update(np.unique(labels[bottom:height, :]).tolist())
    border_labels.update(np.unique(labels[:, 0:left + 1]).tolist())
    border_labels.update(np.unique(labels[:, right:width]).tolist())

    cleaned_inv = inv.copy()
    for label_id in border_labels:
        if label_id == 0:
            continue
        cleaned_inv[labels == label_id] = 0

    cleaned_bw = 255 - cleaned_inv
    return cleaned_bw


img = cv2.imread("output_text_mask/output_rotated.jpg")
if img is None:
    raise FileNotFoundError("Không đọc được ảnh: output_text_mask/output_rotated.jpg")

bw = binarize_black_white(img, threshold=220)
cv2.imwrite("output_text_mask/binary_threshold_230.png", bw)

# bw_no_border = remove_border_frame(bw, border_pad=1)
# cv2.imwrite("output_text_mask/binary_no_border.png", bw_no_border)
