import cv2
import numpy as np

# Read the image
image_path = 'core_image.png'
image = cv2.imread(image_path)

if image is None:
    print(f"Error: Could not read image from {image_path}")
    exit()

# Get original dimensions
h, w = image.shape[:2]

# Downsize to create smaller image where you can see individual pixels
scale_factor = 6  # Adjust this: higher = smaller image (e.g., 5, 10, 20)

new_w = w // scale_factor
new_h = h // scale_factor

# Downsize the image
downsized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

# Convert to grayscale
gray = cv2.cvtColor(downsized, cv2.COLOR_BGR2GRAY)

# Convert to binary (only black and white)
_, binary = cv2.threshold(gray, 237, 255, cv2.THRESH_BINARY)

# Save the result
output_path = 'downsized_output_2.jpg'
cv2.imwrite(output_path, binary)

print(f"Original size: {w}x{h}")
print(f"Downsized to: {new_w}x{new_h}")
print(f"Downsized image saved to: {output_path}")
