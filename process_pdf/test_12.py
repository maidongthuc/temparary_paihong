import cv2
import numpy as np
import sys

# ====== CẤU HÌNH ======
CONTOUR_RANK = 2              # lấy contour lớn thứ mấy (1=lớn nhất, 2=lớn thứ 2, ...)
APPROX_EPSILON = 0.01         # hệ số xấp xỉ đa giác (nhỏ = nhiều cạnh, lớn = ít cạnh)
EDGE_TO_REMOVE = None         # index cạnh cần xoá, None = không xoá
STOP_AT_INTERSECTION = True   # gặp giao điểm với cạnh khác thì dừng cạnh ở đó
MIN_AREA = 100
# ========================


def _cross_2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def segment_intersection(
    p1: np.ndarray,
    p2: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    eps: float = 1e-9,
):
    """
    Trả về giao điểm của 2 đoạn thẳng nếu có, kèm tham số t,u.

    Segment A: p1 + t*(p2-p1), t in [0,1]
    Segment B: q1 + u*(q2-q1), u in [0,1]
    """
    r = p2 - p1
    s = q2 - q1

    denom = _cross_2d(r, s)
    qp = q1 - p1

    if abs(denom) < eps:
        # song song / đồng tuyến -> bỏ qua cho use-case này
        return None

    t = _cross_2d(qp, s) / denom
    u = _cross_2d(qp, r) / denom

    if -eps <= t <= 1 + eps and -eps <= u <= 1 + eps:
        intersection = p1 + t * r
        return intersection, float(t), float(u)

    return None


def get_adjacent_edge_indices(edge_idx: int, num_edges: int) -> set[int]:
    prev_idx = (edge_idx - 1) % num_edges
    next_idx = (edge_idx + 1) % num_edges
    return {edge_idx, prev_idx, next_idx}


def clip_edge_at_first_intersection(
    pts: np.ndarray,
    edge_idx: int,
) -> tuple[np.ndarray, int | None, np.ndarray | None]:
    """
    Với cạnh edge_idx (p1->p2), tìm giao điểm đầu tiên với cạnh khác.
    Bỏ qua 2 cạnh kề (vì luôn chạm tại đỉnh chung).

    Returns:
        stop_point: điểm dừng (intersection hoặc p2 nếu không có)
        hit_edge_idx: index cạnh bị cắt (None nếu không có)
        hit_point: tọa độ giao điểm (None nếu không có)
    """
    num_edges = len(pts)
    p1 = pts[edge_idx].astype(np.float64)
    p2 = pts[(edge_idx + 1) % num_edges].astype(np.float64)

    ignore_set = get_adjacent_edge_indices(edge_idx, num_edges)

    best_t = None
    best_edge = None
    best_point = None

    for j in range(num_edges):
        if j in ignore_set:
            continue

        q1 = pts[j].astype(np.float64)
        q2 = pts[(j + 1) % num_edges].astype(np.float64)

        result = segment_intersection(p1, p2, q1, q2)
        if result is None:
            continue

        inter_pt, t, _ = result

        # bỏ giao điểm ngay tại đầu mút p1 (t~0), chỉ quan tâm đi tới phía trước
        if t <= 1e-6:
            continue

        if best_t is None or t < best_t:
            best_t = t
            best_edge = j
            best_point = inter_pt

    if best_point is None:
        return p2, None, None

    return best_point, best_edge, best_point


def main():
    img = cv2.imread("result_2.png")
    if img is None:
        raise RuntimeError("Không đọc được ảnh: result_2.png")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    # bỏ contour nhỏ
    contours = [c for c in contours if cv2.contourArea(c) > MIN_AREA]
    print(f"Tổng contours (area > {MIN_AREA}): {len(contours)}")

    if len(contours) < CONTOUR_RANK:
        raise ValueError(f"Không đủ contour (cần ít nhất {CONTOUR_RANK})")

    # sắp xếp theo area giảm dần, lấy contour theo rank
    contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)
    target_contour = contours_sorted[CONTOUR_RANK - 1]
    print(f"Contour rank {CONTOUR_RANK}: area = {cv2.contourArea(target_contour):.0f}")

    # xấp xỉ thành đa giác để có các cạnh rõ ràng
    peri = cv2.arcLength(target_contour, True)
    approx = cv2.approxPolyDP(target_contour, APPROX_EPSILON * peri, True)
    pts = approx.reshape(-1, 2)
    num_edges = len(pts)
    print(f"Số cạnh sau xấp xỉ: {num_edges}")

    vis = img.copy()
    vis_stop = img.copy()

    # bảng màu để phân biệt cạnh
    colors = []
    np.random.seed(42)
    for _ in range(num_edges):
        colors.append((
            int(np.random.randint(50, 256)),
            int(np.random.randint(50, 256)),
            int(np.random.randint(50, 256)),
        ))

    print("\n" + "=" * 95)
    print(
        f"{'Index':<7} {'Từ':<16} {'Đến':<16} {'Độ dài':<10} {'Góc (°)':<10} "
        f"{'Dừng tại':<16} {'Giao với cạnh':<12}"
    )
    print("=" * 95)

    for i in range(num_edges):
        p1 = pts[i].astype(np.float64)
        p2 = pts[(i + 1) % num_edges].astype(np.float64)

        # độ dài cạnh
        length = np.linalg.norm(p2 - p1)

        # góc cạnh (so với trục x)
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        angle = np.degrees(np.arctan2(dy, dx))

        # bản đầy đủ (không cắt)
        cv2.line(
            vis,
            tuple(np.round(p1).astype(int)),
            tuple(np.round(p2).astype(int)),
            colors[i],
            2,
        )

        # tìm điểm dừng theo giao điểm
        if STOP_AT_INTERSECTION:
            stop_point, hit_edge_idx, hit_point = clip_edge_at_first_intersection(pts, i)
        else:
            stop_point, hit_edge_idx, hit_point = p2, None, None

        # vẽ cạnh bị cắt (đến giao điểm thì dừng)
        cv2.line(
            vis_stop,
            tuple(np.round(p1).astype(int)),
            tuple(np.round(stop_point).astype(int)),
            colors[i],
            2,
        )

        # đánh số ở giữa đoạn đang hiển thị
        mid_x = int(round((p1[0] + stop_point[0]) / 2))
        mid_y = int(round((p1[1] + stop_point[1]) / 2))
        cv2.putText(
            vis_stop,
            str(i),
            (mid_x + 5, mid_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            colors[i],
            2,
        )

        # đánh dấu đỉnh
        cv2.circle(vis_stop, tuple(np.round(p1).astype(int)), 4, (0, 0, 255), -1)

        stop_txt = f"({int(round(stop_point[0])):>4},{int(round(stop_point[1])):>4})"
        hit_txt = "-" if hit_edge_idx is None else str(hit_edge_idx)

        print(
            f"  {i:<5} ({int(round(p1[0])):>4},{int(round(p1[1])):>4})  "
            f"({int(round(p2[0])):>4},{int(round(p2[1])):>4})  {length:>8.1f}  "
            f"{angle:>8.1f}  {stop_txt:<16} {hit_txt:<12}"
        )

        # nếu có giao điểm thì đánh dấu chấm vàng
        if hit_point is not None:
            hp = tuple(np.round(hit_point).astype(int))
            cv2.circle(vis_stop, hp, 5, (0, 255, 255), -1)

    print("=" * 95)

    cv2.imwrite("edges_labeled_full.png", vis)
    cv2.imwrite("edges_stop_at_intersection.png", vis_stop)

    print("\n=> Đã lưu:")
    print("   edges_labeled_full.png        (cạnh đầy đủ)")
    print("   edges_stop_at_intersection.png (cạnh dừng tại giao điểm)")

    # ====== XOÁ CẠNH (tùy chọn) ======
    edge_idx = EDGE_TO_REMOVE

    # hỗ trợ command line: python test_12.py 3
    if edge_idx is None and len(sys.argv) > 1:
        edge_idx = int(sys.argv[1])

    if edge_idx is not None:
        if edge_idx < 0 or edge_idx >= num_edges:
            raise ValueError(f"Index {edge_idx} không hợp lệ (0..{num_edges - 1})")

        p1 = pts[edge_idx].astype(np.float64)
        p2 = pts[(edge_idx + 1) % num_edges].astype(np.float64)

        if STOP_AT_INTERSECTION:
            stop_point, hit_edge_idx, _ = clip_edge_at_first_intersection(pts, edge_idx)
            remove_to = stop_point
            print(
                f"\n=> Xoá cạnh {edge_idx} từ {tuple(np.round(p1).astype(int))} "
                f"đến {tuple(np.round(remove_to).astype(int))}"
                + (f" (giao cạnh {hit_edge_idx})" if hit_edge_idx is not None else "")
            )
        else:
            remove_to = p2
            print(f"\n=> Xoá cạnh {edge_idx}: {tuple(np.round(p1).astype(int))} -> {tuple(np.round(remove_to).astype(int))}")

        # xoá trên ảnh gốc
        img_removed = img.copy()
        cv2.line(
            img_removed,
            tuple(np.round(p1).astype(int)),
            tuple(np.round(remove_to).astype(int)),
            (255, 255, 255),
            3,
        )

        # xoá trên ảnh nhị phân
        thresh_removed = thresh.copy()
        cv2.line(
            thresh_removed,
            tuple(np.round(p1).astype(int)),
            tuple(np.round(remove_to).astype(int)),
            0,
            3,
        )

        cv2.imwrite("img_edge_removed.png", img_removed)
        cv2.imwrite("thresh_edge_removed.png", thresh_removed)

        print("=> Đã lưu:")
        print("   img_edge_removed.png")
        print("   thresh_edge_removed.png")
    else:
        print("\n=> Nếu muốn xoá cạnh theo index:")
        print("   python test_12.py <index_cạnh>")
        print("   Ví dụ: python test_12.py 3")


if __name__ == "__main__":
    main()
