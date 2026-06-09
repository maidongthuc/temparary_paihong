from pdf2image import convert_from_path
from pathlib import Path
from datetime import datetime
import math
from typing import Optional

import cv2
import fitz  # PyMuPDF
import numpy as np

POPPLER_PATH = (
    r"C:\Users\Asus\Downloads\Release-26.02.0-0"
    r"\poppler-26.02.0\Library\bin"
)


def pdf_to_jpg(pdf_path: str) -> list[str]:
    """
    Convert PDF pages to JPG images.

    Format:
        file_name_yyyymmdd_page_{index}.jpg

    Args:
        pdf_path: Path to PDF file

    Returns:
        List of generated JPG file paths
    """

    try:
        # Create output folder
        output_folder = Path("output")
        output_folder.mkdir(parents=True, exist_ok=True)

        # Get PDF file name without extension
        file_name = Path(pdf_path).stem

        # Current date
        current_date = datetime.now().strftime("%Y%m%d")

        # Convert PDF to images
        images = convert_from_path(
            pdf_path,
            poppler_path=POPPLER_PATH,
        )

        output_paths = []

        # Save each page
        for index, image in enumerate(images, start=1):

            image_name = (
                f"{file_name}_{current_date}_page_{index}.jpg"
            )

            output_path = output_folder / image_name

            image.save(output_path, "JPEG")

            output_paths.append(str(output_path))

        return output_paths

    except Exception as error:
        print(f"[ERROR] PDF to JPG conversion failed: {error}")
        return []


# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = Path("output")

DPI = 300
TEXT_BBOX_MARGIN_PX = 2
TEXT_MASK_DILATE_PX = 1
BACKGROUND_THRESHOLD = 245
LEFT_SPLIT_RATIO = 0.50
FINAL_VERTICAL_CORRECTION_DEG = -10.5
SAVE_DEBUG_IMAGES = False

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


def rect_to_pixel_rect(
    rect: fitz.Rect,
    image_width: int,
    image_height: int,
    dpi: int,
    margin_px: int = 0,
) -> Optional[tuple[int, int, int, int]]:
    """
    Convert a PDF rectangle from point units to pixel coordinates.

    Args:
        rect: PDF rectangle in point units.
        image_width: Rendered image width.
        image_height: Rendered image height.
        dpi: Render resolution.
        margin_px: Extra margin around the rectangle.

    Returns:
        Pixel rectangle as (x1, y1, x2, y2), or None if invalid.
    """
    scale = dpi / 72.0

    x1 = int(math.floor(rect.x0 * scale)) - margin_px
    y1 = int(math.floor(rect.y0 * scale)) - margin_px
    x2 = int(math.ceil(rect.x1 * scale)) + margin_px
    y2 = int(math.ceil(rect.y1 * scale)) + margin_px

    x1 = max(0, min(image_width - 1, x1))
    y1 = max(0, min(image_height - 1, y1))
    x2 = max(0, min(image_width, x2))
    y2 = max(0, min(image_height, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def point_to_pixel(point: fitz.Point, dpi: int) -> tuple[int, int]:
    """
    Convert a PDF point to rendered image pixel coordinates.

    Args:
        point: PDF point.
        dpi: Render resolution.

    Returns:
        Pixel coordinate as (x, y).
    """
    scale = dpi / 72.0

    x = int(round(point.x * scale))
    y = int(round(point.y * scale))

    return x, y


def rgb_float_to_bgr(
    color: Optional[tuple[float, float, float]],
) -> tuple[int, int, int]:
    """
    Convert PyMuPDF RGB float color to OpenCV BGR uint8 color.

    Args:
        color: RGB color with values in range 0..1.

    Returns:
        BGR color with values in range 0..255.
    """
    if color is None:
        return 0, 0, 0

    red = int(round(color[0] * 255))
    green = int(round(color[1] * 255))
    blue = int(round(color[2] * 255))

    return blue, green, red


def build_text_mask_from_pdf(
    page: fitz.Page,
    image_shape: tuple[int, int, int],
    dpi: int,
    margin_px: int = 2,
    dilate_px: int = 1,
) -> np.ndarray:
    """
    Build a text mask from real PDF text objects.

    Args:
        page: PyMuPDF page object.
        image_shape: Rendered image shape.
        dpi: Render resolution.
        margin_px: Extra margin around each character box.
        dilate_px: Text mask dilation radius.

    Returns:
        Single-channel text mask. Text regions are 255.
    """
    image_height, image_width = image_shape[:2]
    text_mask = np.zeros((image_height, image_width), dtype=np.uint8)

    raw_dict = page.get_text("rawdict")
    found_char = False

    for block in raw_dict.get("blocks", []):
        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):
            for span in line.get("spans", []):
                for char in span.get("chars", []):
                    char_text = char.get("c", "")

                    if not char_text.strip():
                        continue

                    bbox = char.get("bbox")

                    if bbox is None:
                        continue

                    pixel_rect = rect_to_pixel_rect(
                        rect=fitz.Rect(bbox),
                        image_width=image_width,
                        image_height=image_height,
                        dpi=dpi,
                        margin_px=margin_px,
                    )

                    if pixel_rect is None:
                        continue

                    x1, y1, x2, y2 = pixel_rect
                    text_mask[y1:y2, x1:x2] = 255
                    found_char = True

    if not found_char:
        text_dict = page.get_text("dict")

        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    span_text = span.get("text", "")

                    if not span_text.strip():
                        continue

                    bbox = span.get("bbox")

                    if bbox is None:
                        continue

                    pixel_rect = rect_to_pixel_rect(
                        rect=fitz.Rect(bbox),
                        image_width=image_width,
                        image_height=image_height,
                        dpi=dpi,
                        margin_px=margin_px,
                    )

                    if pixel_rect is None:
                        continue

                    x1, y1, x2, y2 = pixel_rect
                    text_mask[y1:y2, x1:x2] = 255

    if dilate_px > 0:
        kernel_size = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        text_mask = cv2.dilate(text_mask, kernel, iterations=1)

    return text_mask


def erase_text_pixels(
    image_bgr: np.ndarray,
    text_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Erase text pixels from a rendered PDF page using the PDF text mask only.

    Args:
        image_bgr: Rendered BGR image.
        text_mask: Text mask from the PDF text layer.

    Returns:
        A tuple of (cleaned_image, delete_mask).
    """
    cleaned_image = image_bgr.copy()

    non_background_mask = np.any(image_bgr < BACKGROUND_THRESHOLD, axis=2)
    delete_mask_bool = (text_mask > 0) & non_background_mask

    cleaned_image[delete_mask_bool] = (255, 255, 255)

    delete_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    delete_mask[delete_mask_bool] = 255

    return cleaned_image, delete_mask


def sample_cubic_bezier(
    p0: fitz.Point,
    p1: fitz.Point,
    p2: fitz.Point,
    p3: fitz.Point,
    steps: int = 60,
) -> list[fitz.Point]:
    """
    Sample a cubic Bezier curve into small line segments.

    Args:
        p0: Start point.
        p1: First control point.
        p2: Second control point.
        p3: End point.
        steps: Number of curve samples.

    Returns:
        List of sampled points.
    """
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
    dpi: int,
) -> np.ndarray:
    """
    Repaint PDF vector drawings on an image.

    Args:
        image_bgr: Image after text erasing.
        page: PyMuPDF page object.
        dpi: Render resolution.

    Returns:
        Image with PDF vector drawings repainted.
    """
    result_image = image_bgr.copy()
    scale = dpi / 72.0

    for drawing in page.get_drawings():
        stroke_color = drawing.get("color")
        color_bgr = rgb_float_to_bgr(stroke_color)

        stroke_width_pt = drawing.get("width", 0.5)

        if stroke_width_pt is None or stroke_width_pt <= 0:
            stroke_width_pt = 0.5

        thickness = max(1, int(round(stroke_width_pt * scale)))

        for item in drawing.get("items", []):
            item_type = item[0]

            if item_type == "l":
                point_1 = item[1]
                point_2 = item[2]

                cv2.line(
                    result_image,
                    point_to_pixel(point_1, dpi),
                    point_to_pixel(point_2, dpi),
                    color_bgr,
                    thickness,
                    cv2.LINE_AA,
                )

            elif item_type == "c":
                point_0 = item[1]
                point_1 = item[2]
                point_2 = item[3]
                point_3 = item[4]

                sampled_points = sample_cubic_bezier(
                    point_0,
                    point_1,
                    point_2,
                    point_3,
                )

                pixel_points = [
                    point_to_pixel(point, dpi)
                    for point in sampled_points
                ]

                for point_a, point_b in zip(
                    pixel_points[:-1],
                    pixel_points[1:],
                ):
                    cv2.line(
                        result_image,
                        point_a,
                        point_b,
                        color_bgr,
                        thickness,
                        cv2.LINE_AA,
                    )

            elif item_type == "re":
                rect = item[1]

                x1 = int(round(rect.x0 * scale))
                y1 = int(round(rect.y0 * scale))
                x2 = int(round(rect.x1 * scale))
                y2 = int(round(rect.y1 * scale))

                cv2.rectangle(
                    result_image,
                    (x1, y1),
                    (x2, y2),
                    color_bgr,
                    thickness,
                    cv2.LINE_AA,
                )

            elif item_type == "qu":
                quad = item[1]

                try:
                    quad_points = [
                        quad.ul,
                        quad.ur,
                        quad.lr,
                        quad.ll,
                        quad.ul,
                    ]

                    pixel_points = [
                        point_to_pixel(point, dpi)
                        for point in quad_points
                    ]

                    for point_a, point_b in zip(
                        pixel_points[:-1],
                        pixel_points[1:],
                    ):
                        cv2.line(
                            result_image,
                            point_a,
                            point_b,
                            color_bgr,
                            thickness,
                            cv2.LINE_AA,
                        )
                except Exception:
                    continue

    return result_image


def process_pdf_text_and_lines(
    input_pdf: Path,
    output_dir: Path,
) -> list[Path]:
    """
    Remove PDF text and repaint vector drawings.

    Args:
        input_pdf: Input PDF path.
        output_dir: Output directory.

    Returns:
        List of clean page image paths.
    """
    if not input_pdf.exists():
        raise FileNotFoundError(f"PDF file not found: {input_pdf}")

    output_dir.mkdir(parents=True, exist_ok=True)

    clean_image_paths: list[Path] = []

    source_doc = fitz.open(str(input_pdf))

    try:
        for page_index in range(len(source_doc)):
            page = source_doc[page_index]

            print(f"Processing clean page {page_index + 1}/{len(source_doc)}...")

            image_bgr = render_page_to_bgr(page, DPI)

            text_mask = build_text_mask_from_pdf(
                page=page,
                image_shape=image_bgr.shape,
                dpi=DPI,
                margin_px=TEXT_BBOX_MARGIN_PX,
                dilate_px=TEXT_MASK_DILATE_PX,
            )

            erased_image, _ = erase_text_pixels(
                image_bgr=image_bgr,
                text_mask=text_mask,
            )

            final_image = draw_pdf_drawings_on_image(
                image_bgr=erased_image,
                page=page,
                dpi=DPI,
            )

            page_name = f"page_{page_index + 1:03d}"
            clean_image_path = output_dir / f"{page_name}_clean.png"

            cv2.imwrite(str(clean_image_path), final_image)
            clean_image_paths.append(clean_image_path)

    finally:
        source_doc.close()

    print("PDF text removal completed.")
    print(f"Clean pages saved to: {output_dir}")

    return clean_image_paths

def crop_non_white_margin(
    image: np.ndarray,
    threshold: int = 250,
    padding: int = 40,
) -> np.ndarray:
    """
    Crop the image around non-white pixels.

    Args:
        image: Input BGR image.
        threshold: Pixels darker than this value are treated as content.
        padding: Extra white margin kept around the content.

    Returns:
        Cropped BGR image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    content_mask = gray < threshold

    ys, xs = np.where(content_mask)

    if len(xs) == 0 or len(ys) == 0:
        return image

    height, width = image.shape[:2]

    x1 = max(0, int(xs.min()) - padding)
    y1 = max(0, int(ys.min()) - padding)
    x2 = min(width - 1, int(xs.max()) + padding)
    y2 = min(height - 1, int(ys.max()) + padding)

    return image[y1:y2 + 1, x1:x2 + 1]


def rotate_image_bound(
    image: np.ndarray,
    angle_deg: float,
    border_value: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """
    Rotate an image without cutting off the content.

    Args:
        image: Input BGR image.
        angle_deg: Rotation angle in degrees.
        border_value: Background color for new empty regions.

    Returns:
        Rotated BGR image.
    """
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    abs_cos = abs(rotation_matrix[0, 0])
    abs_sin = abs(rotation_matrix[0, 1])

    new_width = int((height * abs_sin) + (width * abs_cos))
    new_height = int((height * abs_cos) + (width * abs_sin))

    rotation_matrix[0, 2] += (new_width / 2.0) - center[0]
    rotation_matrix[1, 2] += (new_height / 2.0) - center[1]

    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )

    return rotated


def detect_reference_line_angle(image: np.ndarray) -> float:
    """
    Detect the angle of the main center guide line.

    Args:
        image: Input BGR image.

    Returns:
        Detected line angle in degrees.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    edges = cv2.Canny(blur, 40, 120)

    height, width = gray.shape[:2]

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=int(width * 0.35),
        maxLineGap=25,
    )

    if lines is None:
        return 0.0

    center_y = height / 2.0
    best_score = -1e9
    best_angle = 0.0

    for line in lines[:, 0]:
        x1, y1, x2, y2 = line

        dx = x2 - x1
        dy = y2 - y1

        length = float(np.hypot(dx, dy))
        angle = float(np.degrees(np.arctan2(dy, dx)))

        while angle > 90.0:
            angle -= 180.0

        while angle < -90.0:
            angle += 180.0

        if abs(angle) > 35.0:
            continue

        mid_y = (y1 + y2) / 2.0
        center_penalty = abs(mid_y - center_y)

        score = length - (1.2 * center_penalty) - (5.0 * abs(angle))

        if score > best_score:
            best_score = score
            best_angle = angle

    return best_angle


def crop_largest_connected_component(
    image: np.ndarray,
    threshold: int = 245,
    padding: int = 25,
    close_kernel_size: int = 21,
    dilate_kernel_size: int = 11,
) -> np.ndarray:
    """
    Crop the image around the largest connected component.

    Args:
        image: Input BGR image.
        threshold: Pixels darker than this value are treated as line content.
        padding: Extra white margin around the selected component.
        close_kernel_size: Morphological close kernel size.
        dilate_kernel_size: Dilation kernel size.

    Returns:
        Cropped BGR image containing the largest component.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary_mask = (gray < threshold).astype(np.uint8) * 255

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (close_kernel_size, close_kernel_size),
    )
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (dilate_kernel_size, dilate_kernel_size),
    )

    merged_mask = cv2.morphologyEx(
        binary_mask,
        cv2.MORPH_CLOSE,
        close_kernel,
    )
    merged_mask = cv2.dilate(merged_mask, dilate_kernel, iterations=1)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        merged_mask,
        connectivity=8,
    )

    if num_labels <= 1:
        return image

    largest_label = 1
    largest_area = stats[1, cv2.CC_STAT_AREA]

    for label_id in range(2, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]

        if area > largest_area:
            largest_area = area
            largest_label = label_id

    x = stats[largest_label, cv2.CC_STAT_LEFT]
    y = stats[largest_label, cv2.CC_STAT_TOP]
    w = stats[largest_label, cv2.CC_STAT_WIDTH]
    h = stats[largest_label, cv2.CC_STAT_HEIGHT]

    height, width = image.shape[:2]

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)

    return image[y1:y2, x1:x2]


def save_debug_image(
    output_folder: Path,
    image_stem: str,
    step_name: str,
    image: np.ndarray,
) -> None:
    """
    Save an intermediate debug image.

    Args:
        output_folder: Folder used to save debug images.
        image_stem: Base name of the input image.
        step_name: Processing step name.
        image: Image to save.
    """
    debug_path = output_folder / f"{image_stem}_{step_name}.png"
    cv2.imwrite(str(debug_path), image)


def extract_left_insole(
    image_path: str,
    output_folder: str = "output",
    split_ratio: float = 0.50,
    final_vertical_correction_deg: float = 0.0,
    save_debug_images: bool = False,
) -> str:
    """
    Extract the left insole from a clean page image.

    Args:
        image_path: Clean page image path.
        output_folder: Output folder.
        split_ratio: Width ratio used to keep the left part of the image.
        final_vertical_correction_deg: Extra fine rotation after 90 degrees.
        save_debug_images: If True, save intermediate debug images.

    Returns:
        Final output image path.
    """
    image = cv2.imread(image_path)

    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    output_dir = Path(output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_stem = Path(image_path).stem
    _, width = image.shape[:2]

    left_area = image[:, :int(width * split_ratio)].copy()

    left_crop = crop_non_white_margin(
        image=left_area,
        threshold=250,
        padding=60,
    )

    detected_angle = detect_reference_line_angle(left_crop)

    deskewed = rotate_image_bound(left_crop, -detected_angle)

    deskewed_crop = crop_non_white_margin(
        image=deskewed,
        threshold=250,
        padding=40,
    )

    vertical = cv2.rotate(deskewed_crop, cv2.ROTATE_90_CLOCKWISE)

    if abs(final_vertical_correction_deg) > 1e-6:
        vertical = rotate_image_bound(vertical, final_vertical_correction_deg)

    main_component_crop = crop_largest_connected_component(
        image=vertical,
        threshold=245,
        padding=25,
        close_kernel_size=21,
        dilate_kernel_size=11,
    )

    final_crop = crop_non_white_margin(
        image=main_component_crop,
        threshold=250,
        padding=20,
    )

    output_path = output_dir / f"{image_stem}_left_L.jpg"

    cv2.imwrite(
        str(output_path),
        final_crop,
        [int(cv2.IMWRITE_JPEG_QUALITY), 100],
    )

    if save_debug_images:
        save_debug_image(output_dir, image_stem, "01_left_area", left_area)
        save_debug_image(output_dir, image_stem, "02_left_crop", left_crop)
        save_debug_image(output_dir, image_stem, "03_deskewed", deskewed)
        save_debug_image(
            output_dir,
            image_stem,
            "04_deskewed_crop",
            deskewed_crop,
        )
        save_debug_image(output_dir, image_stem, "05_vertical", vertical)
        save_debug_image(
            output_dir,
            image_stem,
            "06_main_component_crop",
            main_component_crop,
        )
        save_debug_image(output_dir, image_stem, "07_final_crop", final_crop)

    print(f"[INFO] Detected guide line angle: {detected_angle:.2f} degrees")
    print(f"[INFO] Output saved: {output_path}")

    return str(output_path)


if __name__ == "__main__":

    pdf_file = "pdf_1.pdf"

    jpg_files = pdf_to_jpg(pdf_file)

    print("Generated JPG files:")

    if not jpg_files:
        print("[ERROR] No JPG file generated.")
        raise SystemExit(1)

    path_image = jpg_files[0]
    print(path_image)

    clean_image_paths = process_pdf_text_and_lines(
        input_pdf=Path(pdf_file),
        output_dir=Path("output"),
    )

    if not clean_image_paths:
        print("[ERROR] No clean page image generated.")
        raise SystemExit(1)

    final_output_paths = []

    for clean_image_path in clean_image_paths:
        final_path = extract_left_insole(
            image_path=str(clean_image_path),
            output_folder="output",
            split_ratio=LEFT_SPLIT_RATIO,
            final_vertical_correction_deg=FINAL_VERTICAL_CORRECTION_DEG,
            save_debug_images=SAVE_DEBUG_IMAGES,
        )

        final_output_paths.append(final_path)

    print("Final output files:")

    for final_path in final_output_paths:
        print(final_path)