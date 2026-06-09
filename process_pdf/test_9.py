import cv2
import numpy as np

def crop_black_object(path_image, output_path, black_thresh=10, padding=0):
    """
    Cắt ảnh khít theo object màu đen trên nền trắng.
    
    Args:
        path_image (str): đường dẫn ảnh input
        output_path (str): đường dẫn ảnh output đã crop
        black_thresh (int): ngưỡng coi là 'đen' (0..255), mặc định 10
        padding (int): nới thêm viền sau khi crop (pixel), mặc định 0
    
    Returns:
        cropped (np.ndarray): ảnh đã crop
        bbox (x_min, y_min, x_max, y_max): toạ độ vùng crop
    """
    img = cv2.imread(path_image)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path_image}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # pixel đen: giá trị xám <= black_thresh
    mask_black = gray <= black_thresh

    # Không có pixel đen
    if not np.any(mask_black):
        raise ValueError("Không tìm thấy vùng màu đen để crop.")

    ys, xs = np.where(mask_black)
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    # padding
    h, w = gray.shape
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(w - 1, x_max + padding)
    y_max = min(h - 1, y_max + padding)

    cropped = img[y_min:y_max + 1, x_min:x_max + 1]
    cv2.imwrite(output_path, cropped)

    return cropped, (x_min, y_min, x_max, y_max)

crop_black_object("output_rotated.jpg", "cropped_99.png", black_thresh=10)