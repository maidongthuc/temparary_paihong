import os
import sys
import cv2
import numpy as np


def smooth_black_lines_keep_size(
    image_path: str,
    output_path: str = None,
    scale: int = 4,
    blur_ksize: int = 5,
    threshold_value: int = 200,
    use_threshold: bool = False,
):
    """
    Làm mượt line đen rồi scale xuống lại kích thước gốc.

    Args:
        image_path: path ảnh input
        output_path: path ảnh output
        scale: phóng to bao nhiêu lần trước khi xử lý
        blur_ksize: kernel Gaussian blur, phải là số lẻ
        threshold_value: ngưỡng nhị phân nếu dùng threshold
        use_threshold: True nếu muốn ảnh trắng/đen rõ, False nếu muốn mềm mịn hơn

    Returns:
        output_path
    """

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Không tìm thấy file: {image_path}")

    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    orig_h, orig_w = gray.shape[:2]

    # 1) Scale up
    upscaled = cv2.resize(
        gray,
        (orig_w * scale, orig_h * scale),
        interpolation=cv2.INTER_CUBIC
    )

    # 2) Blur nhẹ để làm mượt mép
    blurred = cv2.GaussianBlur(upscaled, (blur_ksize, blur_ksize), 0)

    # 3) Tăng tương phản nhẹ
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)

    if use_threshold:
        # Nếu muốn line đen trắng rõ
        _, processed = cv2.threshold(
            enhanced,
            threshold_value,
            255,
            cv2.THRESH_BINARY
        )

        kernel = np.ones((2, 2), np.uint8)
        processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
        processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)
    else:
        # Nếu muốn anti-alias mềm hơn
        processed = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # 4) Scale xuống lại kích thước gốc
    downscaled = cv2.resize(
        processed,
        (orig_w, orig_h),
        interpolation=cv2.INTER_AREA
    )

    # 5) Nếu muốn nền trắng hơn, có thể normalize nhẹ
    result = downscaled

    if output_path is None:
        base, ext = os.path.splitext(image_path)
        output_path = f"{base}_smooth_same_size.png"

    cv2.imwrite(output_path, result)
    return output_path


def main():
    # if len(sys.argv) < 2:
    #     print("Cách dùng:")
    #     print("  python smooth_keep_size.py /path/to/image.png")
    #     print("Hoặc:")
    #     print("  python smooth_keep_size.py /path/to/image.png /path/to/output.png")
    #     sys.exit(1)

    image_path = "output_text_mask/output_rotated.jpg"
    output_path = "output_text_mask/smooth_black_lines.png"

    try:
        saved_path = smooth_black_lines_keep_size(
            image_path=image_path,
            output_path=output_path,
            scale=4,
            blur_ksize=5,
            threshold_value=200,
            use_threshold=False,  # đổi thành True nếu muốn trắng/đen rõ
        )
        print(f"Đã lưu ảnh output tại: {saved_path}")

    except Exception as e:
        print(f"Lỗi: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
