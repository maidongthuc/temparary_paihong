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
    thickness=3
)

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

for cnt in contours:

    if np.array_equal(cnt, largest):
        continue

    cnt_mask = np.zeros((h, w), dtype=np.uint8)

    cv2.drawContours(
        cnt_mask,
        [cnt],
        -1,
        255,
        thickness=3
    )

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

        cv2.drawContours(
            result,
            [cnt],
            -1,
            color,
            2
        )
print("Number of touching contours:", len(touching_contours))
cv2.imwrite("touching_contours_color.png", result)



