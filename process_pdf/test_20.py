import cv2
import numpy as np
from skimage.morphology import skeletonize


def to_skeleton(img_bgr_or_gray, denoise=True):
    """
    Chuyển ảnh đường vẽ đen nền trắng -> skeleton 1-pixel.
    Input:
        - img_bgr_or_gray: numpy array (ảnh BGR hoặc grayscale)
        - denoise: lọc nhiễu nhẹ trước khi skeleton
    Output:
        - skel_255: ảnh skeleton uint8 (0 hoặc 255)
    """

    # 1) grayscale
    if len(img_bgr_or_gray.shape) == 3:
        gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr_or_gray.copy()

    # 2) lọc nhiễu nhẹ (optional)
    if denoise:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 3) nhị phân Otsu: đường đen -> foreground = 1
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (bw == 0).astype(np.uint8)  # đen là 1, trắng là 0

    # 4) skeletonize về 1-pixel
    skel = skeletonize(fg > 0).astype(np.uint8)

    # 5) đổi về 0/255 để dễ lưu/hiển thị
    skel_255 = (skel * 255).astype(np.uint8)
    return skel_255


def find_intersection_points(skel_255, min_neighbors=3, merge_radius=4):
    """
    Tìm các điểm giao nhau của đường từ ảnh skeleton.

    Ý tưởng:
    - pixel skeleton nào có >= min_neighbors láng giềng 8 hướng
      thì xem là pixel giao nhau.
    - gom cụm các pixel giao nhau gần nhau thành 1 điểm.

    Returns:
        points: list[(x, y)]
        intersection_mask_255: mask pixel giao nhau (0/255)
    """
    skel_bin = (skel_255 > 0).astype(np.uint8)

    # Đếm số láng giềng trong cửa sổ 3x3
    # Dùng CV_16U để tương thích nhiều bản OpenCV, rồi ép sang int32 để trừ.
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_sum = cv2.filter2D(skel_bin, cv2.CV_16U, kernel)
    neighbor_count = neighbor_sum.astype(np.int32) - skel_bin.astype(np.int32)

    intersection_mask = ((skel_bin == 1) & (neighbor_count >= min_neighbors)).astype(np.uint8)

    # Gom các điểm giao gần nhau
    if merge_radius > 0:
        merge_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * merge_radius + 1, 2 * merge_radius + 1),
        )
        grouped = cv2.dilate(intersection_mask, merge_kernel, iterations=1)
    else:
        grouped = intersection_mask.copy()

    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    points = []
    for label_id in range(1, num_labels):
        ys, xs = np.where((labels == label_id) & (intersection_mask == 1))

        if len(xs) == 0:
            continue

        x = int(round(xs.mean()))
        y = int(round(ys.mean()))
        points.append((x, y))

    intersection_mask_255 = (intersection_mask * 255).astype(np.uint8)
    return points, intersection_mask_255


def draw_intersections(base_img, points, radius=6):
    """Vẽ điểm giao lên ảnh để debug."""
    if len(base_img.shape) == 2:
        vis = cv2.cvtColor(base_img, cv2.COLOR_GRAY2BGR)
    else:
        vis = base_img.copy()

    for i, (x, y) in enumerate(points, start=1):
        cv2.circle(vis, (x, y), radius, (0, 0, 255), 2)
        cv2.putText(
            vis,
            str(i),
            (x + 6, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return vis


img = cv2.imread("output_text_mask/binary_threshold_200.png")
if img is None:
    raise FileNotFoundError("Khong doc duoc anh: output_text_mask/binary_threshold_230.png")

skel = to_skeleton(img)
cv2.imwrite("output_text_mask/skeleton_230.png", skel)

points, intersection_mask = find_intersection_points(skel, min_neighbors=3, merge_radius=4)
cv2.imwrite("output_text_mask/intersection_mask_230.png", intersection_mask)

vis = draw_intersections(img, points)
cv2.imwrite("output_text_mask/intersections_230.png", vis)

# print(f"So diem giao: {len(points)}")
# for idx, (x, y) in enumerate(points, start=1):
#     print(f"{idx}: (x={x}, y={y})")

# if points:
#     point_min_x = min(points, key=lambda p: p[0])
#     point_max_x = max(points, key=lambda p: p[0])

#     print(f"Diem co x nho nhat: (x={point_min_x[0]}, y={point_min_x[1]})")
#     print(f"Diem co x lon nhat: (x={point_max_x[0]}, y={point_max_x[1]})")
# else:
#     print("Khong co diem giao de tinh min/max y")
