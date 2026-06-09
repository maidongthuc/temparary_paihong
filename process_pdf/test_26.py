import cv2
import numpy as np

# Đọc ảnh
image = cv2.imread("input.jpg")

if image is None:
    raise FileNotFoundError("Không tìm thấy ảnh input.jpg")

# Chuyển sang ảnh xám
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Làm mờ để giảm nhiễu
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Nhị phân hóa ảnh
_, thresh = cv2.threshold(
    blur,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Tìm tất cả contour
contours, hierarchy = cv2.findContours(
    thresh,
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_SIMPLE
)

print("Số contour tìm được:", len(contours))

# Vẽ tất cả contour lên ảnh gốc
result = image.copy()
cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

# Hiển thị kết quả
cv2.imshow("Original", image)
cv2.imshow("Threshold", thresh)
cv2.imshow("Contours", result)

cv2.waitKey(0)
cv2.destroyAllWindows()