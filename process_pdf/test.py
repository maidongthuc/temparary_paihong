import cv2
import numpy as np

img = cv2.imread("object_1.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Làm mượt giảm noise
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Detect edges
edges = cv2.Canny(blur, 50, 150)

# Detect lines
lines = cv2.HoughLinesP(
    edges,
    rho=1,
    theta=np.pi / 180,
    threshold=80,
    minLineLength=50,
    maxLineGap=10
)

# Vẽ line lên ảnh
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

cv2.imwrite("lines_detected.jpg", img)