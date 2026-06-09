import cv2
import numpy as np

def find_intersections_from_skeleton(skel_img):
    """
    skel_img: ảnh skeleton (0/255 hoặc 0/1), 1-pixel width
    return:
      - intersections_mask: mask giao điểm (0/255)
      - points: list tọa độ giao điểm [(x, y), ...]
    """
    # Chuẩn hóa về 0/1
    skel = (skel_img > 0).astype(np.uint8)

    # Kernel đếm 8 láng giềng (không tính chính nó)
    k = np.array([[1, 1, 1],
                  [1, 0, 1],
                  [1, 1, 1]], dtype=np.uint8)

    # Đếm số pixel lân cận là đường
    neighbor_count = cv2.filter2D(skel, ddepth=-1, kernel=k, borderType=cv2.BORDER_CONSTANT)

    # Giao điểm: pixel đường có >=3 láng giềng
    inter = ((skel == 1) & (neighbor_count >= 3)).astype(np.uint8)

    intersections_mask = (inter * 255).astype(np.uint8)

    ys, xs = np.where(inter == 1)
    points = list(zip(xs.tolist(), ys.tolist()))  # (x, y)

    return intersections_mask, points

import cv2

def draw_points_on_image(
    image_path="core_image.png",
    points=None,                     # list [(x,y), ...]
    out_path="core_image_points.png",
    color=(0, 0, 255),              # đỏ (BGR)
    radius=3,                       # phóng to: bán kính 3px
    thickness=-1                    # -1 = chấm đặc
):
    """
    Vẽ danh sách điểm lên ảnh gốc.
    """
    if points is None:
        points = []

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    for (x, y) in points:
        cv2.circle(img, (int(x), int(y)), radius, color, thickness, lineType=cv2.LINE_AA)

    cv2.imwrite(out_path, img)
    return img


skel = cv2.imread("skeleton.png", cv2.IMREAD_GRAYSCALE)
mask, pts = find_intersections_from_skeleton(skel)

cv2.imwrite("intersections.png", mask)
print("So giao diem:", len(pts))
print("Danh sach:", pts[:20])

# mask, points = find_intersections_from_skeleton(skel_img)
draw_points_on_image(
    image_path="core_image.png",
    points=pts,
    out_path="core_image_intersections_3px.png",
    radius=3
)
