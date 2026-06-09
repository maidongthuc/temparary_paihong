import cv2

# Đọc ảnh
img = cv2.imread("result_2.png")

# Chuyển sang grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Threshold
_, thresh = cv2.threshold(
    gray,
    200,
    255,
    cv2.THRESH_BINARY_INV
)

# Tìm contour
contours, hierarchy = cv2.findContours(
    thresh,
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_SIMPLE
)

print("Number of contours:", len(contours))

# Vẽ tất cả contour lên ảnh gốc
result = img.copy()
cv2.drawContours(
    result,
    contours,
    -1,              # -1 = vẽ tất cả contour
    (0, 0, 255),     # màu đỏ
    2                # độ dày
)

cv2.imwrite("contours_9.png", result)