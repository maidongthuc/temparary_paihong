import cv2
import numpy as np

img = cv2.imread("output.jpg", 0)

# Binary
_, th = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)

# Kernel nối line
kernel = np.ones((3,3), np.uint8)

# Nối line
connected = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)

# invert lại
result = 255 - connected

cv2.imwrite("connected.jpg", result)