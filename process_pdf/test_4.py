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

# Tạo ảnh trắng để vẽ
result = np.ones_like(img) * 255

for i, cnt in enumerate(contours):

    # Bỏ contour quá nhỏ nếu muốn
    area = cv2.contourArea(cnt)
    if area < 100:
        continue

    color = (
        np.random.randint(0, 256),
        np.random.randint(0, 256),
        np.random.randint(0, 256),
    )

    # tô vùng kín
    cv2.drawContours(result, [cnt], -1, color, -1)

    # hoặc chỉ vẽ viền:
    # cv2.drawContours(result, [cnt], -1, color, 2)

cv2.imwrite("colored_contours.png", result)