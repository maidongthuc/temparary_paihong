import cv2
import easyocr
import numpy as np
from simple_lama_inpainting import SimpleLama

# -----------------------
# Load image
# -----------------------
img = cv2.imread("object_1.png")


# -----------------------
# OCR detect text
# -----------------------
reader = easyocr.Reader(['en'])

results = reader.readtext(img)

# -----------------------
# Create mask
# -----------------------
mask = np.zeros(img.shape[:2], dtype=np.uint8)

for (bbox, text, prob) in results:

    pts = np.array(bbox).astype(int)

    # fill polygon
    cv2.fillPoly(mask, [pts], 255)

# -----------------------
# AI Inpainting
# -----------------------

simple_lama = SimpleLama()

result = simple_lama(img, mask)

# -----------------------
# Save
# -----------------------
cv2.imwrite("output.png", result)

print("DONE")