import cv2
import numpy as np

def rotate_image_and_save(path_image, angle_deg, output_path):
    """
    Xoay ảnh theo angle_deg và lưu ảnh mới.
    Phần trống được tô nền trắng (255, 255, 255).

    Args:
        path_image (str): đường dẫn ảnh đầu vào
        angle_deg (float): góc xoay (độ). Dương: ngược chiều kim đồng hồ
        output_path (str): đường dẫn ảnh đầu ra
    """
    img = cv2.imread(path_image)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path_image}")

    h, w = img.shape[:2]
    center = (w / 2, h / 2)

    # Ma trận xoay
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    # Tính kích thước mới để không bị cắt ảnh
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    # Dời tâm về giữa khung mới
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    # Xoay + đổ nền trắng cho vùng trống
    rotated = cv2.warpAffine(
        img,
        M,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    cv2.imwrite(output_path, rotated)

rotate_image_and_save("output_text_mask/object_1.png", -90 - 10.325565770965483, "output_text_mask/output_rotated.jpg")