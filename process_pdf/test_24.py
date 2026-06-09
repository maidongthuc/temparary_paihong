import cv2
import numpy as np

img = cv2.imread("output_text_mask/binary_threshold_240.png", cv2.IMREAD_GRAYSCALE)

# Đổi sang ảnh nhị phân: đường = trắng, nền = đen
_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)

# Làm mảnh đường về 1 pixel
thin = cv2.ximgproc.thinning(binary)

# Đổi lại: đường đen, nền trắng
result = cv2.bitwise_not(thin)

cv2.imwrite("output_text_mask/banve_1_pixel.png", result)