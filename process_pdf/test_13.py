import cv2
import numpy as np
from skimage.morphology import skeletonize
from scipy.spatial import cKDTree
import random

def neighbors8_count(bin_img):
    # bin_img: 0/1
    k = np.array([[1,1,1],
                  [1,0,1],
                  [1,1,1]], dtype=np.uint8)
    return cv2.filter2D(bin_img.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)

def component_centroids(mask):
    num, labels, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    centers = []
    for i in range(1, num):
        x, y = cent[i]
        centers.append((int(round(x)), int(round(y))))
    return labels, centers

def extract_segments(image_path, out_path="colored_lines.png"):
    # 1) read grayscale
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Không đọc được ảnh")

    # 2) binary: line đen -> foreground=1
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (bw == 0).astype(np.uint8)  # đen là 1

    # cleanup nhẹ (nếu ảnh nhiễu)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

    # 3) skeleton
    skel = skeletonize(fg > 0).astype(np.uint8)

    # 4) detect intersections + endpoints
    ncnt = neighbors8_count(skel)
    intersections = ((skel == 1) & (ncnt >= 3)).astype(np.uint8)
    endpoints = ((skel == 1) & (ncnt == 1)).astype(np.uint8)

    # 5) cluster giao điểm thành node
    # nở nhẹ để gom cụm giao điểm dày
    inter_dil = cv2.dilate(intersections, np.ones((3,3), np.uint8), iterations=1)
    inter_labels, node_centers = component_centroids(inter_dil)

    # mask node area để cắt nhánh
    node_mask = (inter_dil > 0).astype(np.uint8)

    # 6) remove node area -> remaining branches
    branches = (skel & (1 - node_mask)).astype(np.uint8)

    # 7) connected components of branches
    num_b, b_labels, b_stats, _ = cv2.connectedComponentsWithStats(branches, connectivity=8)

    # build KDTree cho node centers để tìm node gần endpoint
    if len(node_centers) == 0:
        print("Không có giao điểm nào.")
        return

    node_xy = np.array(node_centers, dtype=np.float32)  # (x,y)
    tree = cKDTree(node_xy)

    # output color canvas
    h, w = gray.shape
    color_out = np.full((h, w, 3), 255, dtype=np.uint8)

    valid_segments = []
    colors = []

    for cid in range(1, num_b):
        comp = (b_labels == cid).astype(np.uint8)
        if comp.sum() < 5:
            continue

        # endpoints của component này
        comp_ep = ((comp == 1) & (endpoints == 1))
        ys, xs = np.where(comp_ep)

        if len(xs) < 2:
            # có thể đường kín hoặc bị đứt; bỏ qua hoặc xử lý riêng
            continue

        # nếu >2 endpoint do nhiễu, lấy 2 điểm xa nhau nhất
        pts = np.stack([xs, ys], axis=1)
        if len(pts) > 2:
            # chọn cặp xa nhất
            d2 = ((pts[:,None,:] - pts[None,:,:])**2).sum(-1)
            i, j = np.unravel_index(np.argmax(d2), d2.shape)
            ep_use = np.array([pts[i], pts[j]], dtype=np.float32)
        else:
            ep_use = pts.astype(np.float32)

        # map endpoint -> nearest node
        dists, idxs = tree.query(ep_use, k=1)
        n1, n2 = int(idxs[0]), int(idxs[1])

        # chỉ nhận nhánh nối 2 giao điểm khác nhau
        if n1 == n2:
            continue

        valid_segments.append((cid, n1, n2))

    # 8) draw each segment one color
    random.seed(0)
    for (cid, n1, n2) in valid_segments:
        comp = (b_labels == cid)
        c = [random.randint(30, 230) for _ in range(3)]
        color_out[comp] = c

    # vẽ giao điểm màu đỏ
    for (x, y) in node_centers:
        cv2.circle(color_out, (x, y), 4, (0, 0, 255), -1)

    cv2.imwrite(out_path, color_out)
    print(f"Saved: {out_path}")
    print(f"So giao diem: {len(node_centers)}")
    print(f"So duong hop le (noi 2 giao diem): {len(valid_segments)}")

if __name__ == "__main__":
    extract_segments("core_image.png", "colored_lines.png")
