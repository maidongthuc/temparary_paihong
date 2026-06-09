def render_page_to_bgr(page: fitz.Page, dpi: int) -> np.ndarray:
    """
    Render one PDF page to an OpenCV BGR image.

    Args:
        page: PyMuPDF page object.
        dpi: Render resolution.

    Returns:
        Rendered BGR image.
    """
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)

    pixmap = page.get_pixmap(matrix=matrix, alpha=False)

    image_rgb = np.frombuffer(pixmap.samples, dtype=np.uint8)
    image_rgb = image_rgb.reshape(pixmap.height, pixmap.width, pixmap.n)

    if pixmap.n == 3:
        return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    return cv2.cvtColor(image_rgb, cv2.COLOR_RGBA2BGR)