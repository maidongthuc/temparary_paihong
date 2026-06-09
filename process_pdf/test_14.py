import cv2
import numpy as np
from skimage.morphology import skeletonize

def to_skeleton(img_bgr_or_gray, denoise=True):
    """
    Chuyển ảnh đường vẽ đen nền trắng -> skeleton 1-pixel.
    Input:
        - img_bgr_or_gray: numpy array (ảnh BGR hoặc grayscale)
        - denoise: lọc nhiễu nhẹ trước khi skeleton
    Output:
        - skel_255: ảnh skeleton uint8 (0 hoặc 255)
    """

    # 1) grayscale
    if len(img_bgr_or_gray.shape) == 3:
        gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr_or_gray.copy()

    # 2) lọc nhiễu nhẹ (optional)
    if denoise:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 3) nhị phân Otsu: đường đen -> foreground = 1
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (bw == 0).astype(np.uint8)  # đen là 1, trắng là 0

    # 4) skeletonize về 1-pixel
    skel = skeletonize(fg > 0).astype(np.uint8)

    # 5) đổi về 0/255 để dễ lưu/hiển thị
    skel_255 = (skel * 255).astype(np.uint8)
    return skel_255


img = cv2.imread("binary.png")
skel = to_skeleton(img)
cv2.imwrite("skeleton.png", skel)
