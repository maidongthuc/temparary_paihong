import cv2
import numpy as np

img = cv2.imread("result_2.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(
    gray,
    200,
    255,
    cv2.THRESH_BINARY_INV
)

contours, hierarchy = cv2.findContours(
    thresh,
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_SIMPLE
)
print("Number of contours:", len(contours))
# bỏ contour nhỏ
contours = [c for c in contours if cv2.contourArea(c) > 100]
# contour lớn nhất
largest = max(contours, key=cv2.contourArea)

h, w = thresh.shape

# mask contour lớn nhất
largest_mask = np.zeros((h, w), dtype=np.uint8)
cv2.drawContours(
    largest_mask,
    [largest],
    -1, 
    255,
    thickness=2
)
cv2.imwrite("largest_contour_mask.png", largest_mask)

result = img.copy()

# contour lớn nhất màu xanh lá
cv2.drawContours(
    result,
    [largest],
    -1,
    (0, 255, 0),
    3
)

touching_contours = []
list_masks = []
point = []
print("Number of contours:", len(contours))
for i, cnt in enumerate(contours):

    if np.array_equal(cnt, largest):
        continue

    cnt_mask = np.zeros((h, w), dtype=np.uint8)

    cv2.drawContours(
        cnt_mask,
        [cnt],
        -1,
        255,
        thickness=2
    )
    # cv2.imwrite(f"cnt_{i}_mask.png", cnt_mask)

    overlap = cv2.bitwise_and(
        largest_mask,
        cnt_mask
    )

    if np.count_nonzero(overlap) > 0:

        touching_contours.append(cnt)

        # màu ngẫu nhiên cho contour này
        color = (
            np.random.randint(0, 256),
            np.random.randint(0, 256),
            np.random.randint(0, 256)
        )
        list_masks.append(cnt_mask)
        
        cv2.imwrite(f"main_cnt_{i}_mask.png", cnt_mask)

        cv2.drawContours(
            result,
            [cnt],
            -1,
            color,
            2
        )

# diem ma tat ca mask deu khac 0 (largest_mask + list_masks)
all_masks = [largest_mask] + list_masks
common_points = []
if all_masks:
    common_mask = all_masks[0].copy()
    for m in all_masks[1:]:
        common_mask = cv2.bitwise_and(common_mask, m)

    ys, xs = np.where(common_mask > 0)
    common_points = list(zip(xs.tolist(), ys.tolist()))

print("Common non-zero points:", len(common_points))
if common_points:
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(common_mask)
    center_points = []
    for label in range(1, num_labels):
        cx, cy = centroids[label]
        center_points.append((int(round(cx)), int(round(cy))))

    print("Cluster centers:", len(center_points))
    for pt in center_points:
        point.append(pt)
        print(pt)

    for (x, y) in center_points:
        cv2.circle(result, (x, y), 1, (0, 0, 255), -1)

    # Sắp xếp các điểm theo tọa độ x (trái → phải), nếu x bằng thì theo y
    sorted_points = sorted(center_points, key=lambda p: (p[0], p[1]))

    # Nối các điểm thành đường thẳng màu đỏ
    if len(sorted_points) >= 2:
        pts = np.array(sorted_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(result, [pts], isClosed=False, color=(0, 0, 255), thickness=2)


print("Number of touching contours:", len(touching_contours))
cv2.imwrite("touching_contours_color.png", result)



