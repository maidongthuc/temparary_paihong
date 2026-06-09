import cv2
import numpy as np

# đọc ảnh
img = cv2.imread("object_1.png")

# # grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# threshold để lấy line/object
_, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
cv2.imwrite("thresh.png", thresh)
print(thresh.shape)
# tìm contour ngoài cùng
contours, _ = cv2.findContours(
    thresh,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

debug = np.ones_like(img) * 255

cv2.drawContours(
    debug,
    contours,
    -1,
    (0, 0, 255),   # màu đỏ
    3              # thickness
)

cv2.imwrite("contours.png", debug)