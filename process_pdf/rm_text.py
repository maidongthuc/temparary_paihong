import cv2
import easyocr
import numpy as np

# Load image
img = cv2.imread("object_1.png")

# OCR reader
reader = easyocr.Reader(['en'])

# Detect text
results = reader.readtext(img)

# Create mask
mask = np.zeros(img.shape[:2], dtype=np.uint8)

for (bbox, text, prob) in results:
    # bbox = 4 points
    pts = np.array(bbox).astype(int)

    # Fill text area in mask
    cv2.fillPoly(mask, [pts], 255)

# Remove text using inpaint
result = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)

# Save
cv2.imwrite("output.jpg", result)

print("Done")