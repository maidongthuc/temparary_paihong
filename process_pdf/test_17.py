import numpy as np
import cv2

def extract_all_edges_from_skeleton(skel_img):
    """
    Input:
      skel_img: ảnh skeleton 1-pixel (0/255 hoặc 0/1)
    Output:
      edges: list dict
        {
          'id': int,
          'type': 'open_or_between_nodes' | 'closed_loop' | 'isolated_point',
          'start': (x,y) or None,
          'end': (x,y) or None,
          'length_px': int,
          'pixels': [(x,y), ...]
        }
      degree_map: map degree của skeleton
      keypoints: list pixel node đặc biệt (degree != 2)
    """
    skel = (skel_img > 0).astype(np.uint8)
    H, W = skel.shape

    # 8 hướng
    dirs = [(-1,-1),(0,-1),(1,-1),
            (-1, 0),       (1, 0),
            (-1, 1),(0, 1),(1, 1)]

    def inb(x, y):
        return 0 <= x < W and 0 <= y < H

    def neighbors(x, y):
        out = []
        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if inb(nx, ny) and skel[ny, nx] == 1:
                out.append((nx, ny))
        return out

    # degree map
    kernel = np.array([[1,1,1],[1,0,1],[1,1,1]], dtype=np.uint8)
    degree_map = cv2.filter2D(skel, -1, kernel, borderType=cv2.BORDER_CONSTANT)

    ys, xs = np.where(skel == 1)
    all_pixels = set(zip(xs.tolist(), ys.tolist()))

    keypoints = set()
    for x, y in all_pixels:
        d = int(degree_map[y, x])
        if d != 2:
            keypoints.add((x, y))

    # đánh dấu cạnh đã đi qua (theo cặp pixel kề nhau)
    visited_links = set()
    visited_pixels = set()

    def link(a, b):
        return tuple(sorted((a, b)))

    edges = []
    eid = 0

    # 1) Trace từ keypoints -> keypoints (hoặc endpoint)
    for kp in keypoints:
        kx, ky = kp
        for nb in neighbors(kx, ky):
            lk = link(kp, nb)
            if lk in visited_links:
                continue

            path = [kp]
            visited_pixels.add(kp)

            prev = kp
            cur = nb
            visited_links.add(lk)

            while True:
                path.append(cur)
                visited_pixels.add(cur)

                if cur in keypoints and cur != kp:
                    break

                nbs = neighbors(cur[0], cur[1])
                # bỏ pixel trước đó
                nbs2 = [p for p in nbs if p != prev]

                if len(nbs2) == 0:
                    # dead-end bất thường
                    break
                elif len(nbs2) >= 1:
                    nxt = nbs2[0]
                    lk2 = link(cur, nxt)
                    if lk2 in visited_links:
                        break
                    visited_links.add(lk2)
                    prev, cur = cur, nxt

            start = path[0]
            end = path[-1]

            # đoạn 1 điểm riêng lẻ
            if len(path) == 1:
                etype = "isolated_point"
            else:
                etype = "open_or_between_nodes"

            edges.append({
                "id": eid,
                "type": etype,
                "start": start,
                "end": end,
                "length_px": len(path),
                "pixels": path
            })
            eid += 1

    # 2) Trace closed loops (vùng degree=2 không chạm keypoint)
    remaining = [p for p in all_pixels if p not in visited_pixels]
    rem_set = set(remaining)

    while rem_set:
        start = next(iter(rem_set))
        loop_path = [start]
        visited_pixels.add(start)
        rem_set.discard(start)

        nbs = neighbors(start[0], start[1])
        if len(nbs) == 0:
            edges.append({
                "id": eid,
                "type": "isolated_point",
                "start": start,
                "end": start,
                "length_px": 1,
                "pixels": [start]
            })
            eid += 1
            continue

        prev = start
        cur = nbs[0]

        while True:
            loop_path.append(cur)
            visited_pixels.add(cur)
            rem_set.discard(cur)

            nbs_cur = neighbors(cur[0], cur[1])
            nbs2 = [p for p in nbs_cur if p != prev]

            if len(nbs2) == 0:
                # không khép được, coi như open bất thường
                break

            nxt = nbs2[0]

            if nxt == start:
                # khép vòng
                break

            prev, cur = cur, nxt

            # tránh loop lỗi vô hạn
            if len(loop_path) > len(all_pixels):
                break

        edges.append({
            "id": eid,
            "type": "closed_loop",
            "start": None,
            "end": None,
            "length_px": len(loop_path),
            "pixels": loop_path
        })
        eid += 1

    return edges, degree_map, list(keypoints)

def draw_edges_color(shape_hw, edges):
    H, W = shape_hw
    out = np.full((H, W, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(0)

    for e in edges:
        color = rng.integers(40, 230, size=3).tolist()
        for (x, y) in e["pixels"]:
            out[y, x] = color
    return out


skel = cv2.imread("skeleton.png", cv2.IMREAD_GRAYSCALE)
edges, degree_map, keypoints = extract_all_edges_from_skeleton(skel)

print("Tong canh:", len(edges))
print("Closed loop:", sum(e["type"]=="closed_loop" for e in edges))

vis = draw_edges_color(skel.shape, edges)
cv2.imwrite("all_edges_colored.png", vis)
