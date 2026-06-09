import cv2
import numpy as np

# đọc ảnh
img = cv2.imread("output_text_mask/binary_no_border.png")

# # grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# threshold để lấy line/object
_, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
cv2.imwrite("thresh.png", thresh)
print(thresh.shape)
# tìm contour
contours, _ = cv2.findContours(
    thresh,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)
print(f"Found {len(contours)} contours")

# lấy 2 contour có area lớn nhất
filtered = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
print("Top 2 areas:", [cv2.contourArea(c) for c in filtered])
# print(contours[0].shape)

if len(filtered) < 2:
    print("[WARN] Không đủ 2 contour, sẽ xử lý số contour hiện có.")


# tạo nền trắng
debug = np.ones_like(img) * 255

cv2.drawContours(
    debug,
    filtered,
    -1,
    (0, 0, 255),   # màu đỏ
    3              # thickness
)

cv2.imwrite("contours.png", debug)


# sort từ trái qua phải
filtered = sorted(filtered, key=lambda c: cv2.boundingRect(c)[0])

# cắt từng object
for i, cnt in enumerate(filtered):

    x, y, w, h = cv2.boundingRect(cnt)

    pad = 20

    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])

    crop = img[y1:y2, x1:x2]

    cv2.imwrite(f"output_text_mask/object_{i+1}.png", crop)

print("done")