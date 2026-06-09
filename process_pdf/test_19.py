from pathlib import Path

import cv2
import fitz
import numpy as np


PDF_PATH = Path("pdf_1.pdf")
OUTPUT_DIR = Path("output_text_mask")
DPI = 300
DILATE_PX = 1
BACKGROUND_THRESHOLD = 245


def render_page_to_bgr(page: fitz.Page, dpi: int = 300) -> np.ndarray:
    """Render one PDF page to an OpenCV BGR image."""
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=matrix, alpha=False)

    image = np.frombuffer(pix.samples, dtype=np.uint8)
    image = image.reshape(pix.height, pix.width, pix.n)

    if pix.n == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)


def create_text_mask(
    page: fitz.Page,
    dpi: int = 300,
    dilate_px: int = 1,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Create a binary text mask from PDF text chars using rawdict."""
    scale = dpi / 72.0

    if image_shape is None:
        width = int(round(page.rect.width * scale))
        height = int(round(page.rect.height * scale))
    else:
        height, width = image_shape

    mask = np.zeros((height, width), dtype=np.uint8)

    raw = page.get_text("rawdict")

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):
            for span in line.get("spans", []):
                for char in span.get("chars", []):
                    ch = char.get("c", "")
                    bbox = char.get("bbox")

                    if not ch.strip() or bbox is None:
                        continue

                    x0, y0, x1, y1 = bbox

                    px0 = max(0, int(x0 * scale))
                    py0 = max(0, int(y0 * scale))
                    px1 = min(width, int(x1 * scale))
                    py1 = min(height, int(y1 * scale))

                    if px1 > px0 and py1 > py0:
                        mask[py0:py1, px0:px1] = 255

    if dilate_px > 0:
        kernel_size = 2 * dilate_px + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        mask = cv2.dilate(mask, kernel, iterations=1)

    return mask


def erase_text_pixels(
    image_bgr: np.ndarray,
    text_mask: np.ndarray,
    background_threshold: int = 245,
) -> tuple[np.ndarray, np.ndarray]:
    """Erase text pixels by painting masked non-background pixels to white."""
    cleaned = image_bgr.copy()

    non_background = np.any(image_bgr < background_threshold, axis=2)
    delete_bool = (text_mask > 0) & non_background

    cleaned[delete_bool] = (255, 255, 255)

    delete_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    delete_mask[delete_bool] = 255

    return cleaned, delete_mask


def point_to_pixel(point: fitz.Point, dpi: int) -> tuple[int, int]:
    """Convert a PDF point to pixel coordinates."""
    scale = dpi / 72.0
    return int(round(point.x * scale)), int(round(point.y * scale))


def rgb_float_to_bgr(color: tuple[float, float, float] | None) -> tuple[int, int, int]:
    """Convert PyMuPDF RGB float color (0..1) to OpenCV BGR (0..255)."""
    if color is None:
        return 0, 0, 0

    red = int(round(color[0] * 255))
    green = int(round(color[1] * 255))
    blue = int(round(color[2] * 255))

    return blue, green, red


def sample_cubic_bezier(
    p0: fitz.Point,
    p1: fitz.Point,
    p2: fitz.Point,
    p3: fitz.Point,
    steps: int = 60,
) -> list[fitz.Point]:
    """Sample a cubic Bezier curve into small line segments."""
    points: list[fitz.Point] = []

    for index in range(steps + 1):
        t = index / steps
        one_minus_t = 1.0 - t

        x = (
            one_minus_t**3 * p0.x
            + 3 * one_minus_t**2 * t * p1.x
            + 3 * one_minus_t * t**2 * p2.x
            + t**3 * p3.x
        )
        y = (
            one_minus_t**3 * p0.y
            + 3 * one_minus_t**2 * t * p1.y
            + 3 * one_minus_t * t**2 * p2.y
            + t**3 * p3.y
        )

        points.append(fitz.Point(x, y))

    return points


def draw_pdf_drawings_on_image(
    image_bgr: np.ndarray,
    page: fitz.Page,
    dpi: int = 300,
) -> np.ndarray:
    """Repaint vector drawings from PDF onto the image."""
    result = image_bgr.copy()
    scale = dpi / 72.0

    for drawing in page.get_drawings():
        color_bgr = rgb_float_to_bgr(drawing.get("color"))
        stroke_width_pt = drawing.get("width", 0.5)

        if stroke_width_pt is None or stroke_width_pt <= 0:
            stroke_width_pt = 0.5

        thickness = max(1, int(round(stroke_width_pt * scale)))

        for item in drawing.get("items", []):
            item_type = item[0]

            if item_type == "l":
                p1, p2 = item[1], item[2]
                cv2.line(
                    result,
                    point_to_pixel(p1, dpi),
                    point_to_pixel(p2, dpi),
                    color_bgr,
                    thickness,
                    cv2.LINE_AA,
                )

            elif item_type == "c":
                p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
                sampled = sample_cubic_bezier(p0, p1, p2, p3)
                pixels = [point_to_pixel(p, dpi) for p in sampled]

                for pa, pb in zip(pixels[:-1], pixels[1:]):
                    cv2.line(result, pa, pb, color_bgr, thickness, cv2.LINE_AA)

            elif item_type == "re":
                rect = item[1]
                x1 = int(round(rect.x0 * scale))
                y1 = int(round(rect.y0 * scale))
                x2 = int(round(rect.x1 * scale))
                y2 = int(round(rect.y1 * scale))

                cv2.rectangle(result, (x1, y1), (x2, y2), color_bgr, thickness, cv2.LINE_AA)

            elif item_type == "qu":
                quad = item[1]
                try:
                    quad_points = [quad.ul, quad.ur, quad.lr, quad.ll, quad.ul]
                    pixels = [point_to_pixel(p, dpi) for p in quad_points]

                    for pa, pb in zip(pixels[:-1], pixels[1:]):
                        cv2.line(result, pa, pb, color_bgr, thickness, cv2.LINE_AA)
                except Exception:
                    continue

    return result


def main() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Cannot find PDF: {PDF_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(PDF_PATH))
    try:
        for i, page in enumerate(doc, start=1):
            page_bgr = render_page_to_bgr(page, dpi=DPI)

            text_mask = create_text_mask(
                page,
                dpi=DPI,
                dilate_px=DILATE_PX,
                image_shape=page_bgr.shape[:2],
            )
            mask_path = OUTPUT_DIR / f"page_{i:03d}_mask.png"
            cv2.imwrite(str(mask_path), text_mask)

            erased, delete_mask = erase_text_pixels(
                image_bgr=page_bgr,
                text_mask=text_mask,
                background_threshold=BACKGROUND_THRESHOLD,
            )
            erased_path = OUTPUT_DIR / f"page_{i:03d}_erased.png"
            delete_mask_path = OUTPUT_DIR / f"page_{i:03d}_delete_mask.png"
            cv2.imwrite(str(erased_path), erased)
            cv2.imwrite(str(delete_mask_path), delete_mask)

            redrawn = draw_pdf_drawings_on_image(erased, page, dpi=DPI)
            redrawn_path = OUTPUT_DIR / f"page_{i:03d}_redrawn.png"
            cv2.imwrite(str(redrawn_path), redrawn)

            print(f"Saved: {mask_path}")
            print(f"Saved: {erased_path}")
            print(f"Saved: {delete_mask_path}")
            print(f"Saved: {redrawn_path}")
    finally:
        doc.close()


if __name__ == "__main__":
    main()
