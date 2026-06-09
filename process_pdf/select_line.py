import cv2
import numpy as np

img = cv2.imread("object_1.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

# làm mảnh line / tìm edge
edges = cv2.Canny(thresh, 50, 150)

# tìm các đoạn thẳng
lines = cv2.HoughLinesP(
    edges,
    rho=1,
    theta=np.pi / 180,
    threshold=50,
    minLineLength=40,
    maxLineGap=10
)

debug = img.copy()

if lines is not None:
    print("So line tim duoc:", len(lines))

    for i, line in enumerate(lines):
        x1, y1, x2, y2 = line[0]

        cv2.line(debug, (x1, y1), (x2, y2), (0, 0, 255), 2)

        print(f"Line {i}: ({x1},{y1}) -> ({x2},{y2})")

cv2.imwrite("detected_lines.png", debug)