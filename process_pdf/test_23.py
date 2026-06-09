import cv2
import numpy as np


INPUT_PATH = "output_text_mask/binary_threshold_200.png"
OUTPUT_CLOSED_CONTOURS = "output_text_mask/test_23_closed_contours.png"
OUTPUT_TOUCHED_CLOSED_CONTOURS = "output_text_mask/test_23_touched_closed_contours.png"
OUTPUT_ISOLATED_CLOSED_CONTOURS = "output_text_mask/test_23_isolated_closed_contours.png"

MIN_CONTOUR_AREA = 20
MIN_CONTOUR_PERIMETER = 20
DRAW_THICKNESS = 2
MASK_THICKNESS = 1
DILATE_SIZE = 5
MIN_OVERLAP_PIXELS = 3


def make_color(index):
    return (
        int((37 * index + 80) % 255),
        int((97 * index + 140) % 255),
        int((157 * index + 220) % 255),
    )


def load_binary_image(image_path):
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {image_path}")

    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return binary


def find_contours_with_hierarchy(binary):
    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_NONE,
    )

    if hierarchy is None:
        hierarchy = np.empty((0, 4), dtype=np.int32)
    else:
        hierarchy = hierarchy[0]

    return contours, hierarchy


def is_closed_contour(contour, min_area=0, min_perimeter=0):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    return area >= min_area and perimeter >= min_perimeter


def find_closed_outer_contours(contours, hierarchy, min_area=0, min_perimeter=0):
    closed_contours = []
    closed_indices = []

    for idx, contour in enumerate(contours):
        parent = hierarchy[idx][3] if len(hierarchy) > 0 else -1

        if parent != -1:
            continue

        if not is_closed_contour(contour, min_area=min_area, min_perimeter=min_perimeter):
            continue

        closed_indices.append(idx)
        closed_contours.append(contour)

    return closed_indices, closed_contours


def contour_to_mask(shape, contour, thickness=1):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=thickness)
    return mask


def build_contour_masks(binary, contours, mask_thickness=1, dilate_size=3):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (dilate_size, dilate_size),
    )

    masks = []
    dilated_masks = []

    for contour in contours:
        mask = contour_to_mask(binary.shape, contour, thickness=mask_thickness)
        dilated_mask = cv2.dilate(mask, kernel, iterations=1)
        masks.append(mask)
        dilated_masks.append(dilated_mask)

    return masks, dilated_masks


def find_touched_closed_contours(contours, dilated_masks, min_overlap_pixels=1):
    touched_local_indices = set()
    pair_results = []

    for i in range(len(contours)):
        for j in range(i + 1, len(contours)):
            overlap = cv2.bitwise_and(dilated_masks[i], dilated_masks[j])
            overlap_pixels = cv2.countNonZero(overlap)

            if overlap_pixels < min_overlap_pixels:
                continue

            touched_local_indices.add(i)
            touched_local_indices.add(j)
            pair_results.append(
                {
                    "pair": (i, j),
                    "overlap_pixels": int(overlap_pixels),
                }
            )

    isolated_local_indices = [idx for idx in range(len(contours)) if idx not in touched_local_indices]
    return touched_local_indices, isolated_local_indices, pair_results


def draw_contours(binary, contours, output_path, label_prefix=None):
    result = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    for idx, contour in enumerate(contours, start=1):
        color = make_color(idx)
        cv2.drawContours(result, [contour], -1, color, DRAW_THICKNESS)

        if label_prefix is not None:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.putText(
                result,
                f"{label_prefix}{idx}",
                (x, max(0, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    cv2.imwrite(output_path, result)
    return result


def main():
    binary = load_binary_image(INPUT_PATH)
    contours, hierarchy = find_contours_with_hierarchy(binary)

    closed_indices, closed_contours = find_closed_outer_contours(
        contours,
        hierarchy,
        min_area=MIN_CONTOUR_AREA,
        min_perimeter=MIN_CONTOUR_PERIMETER,
    )

    _, dilated_masks = build_contour_masks(
        binary,
        closed_contours,
        mask_thickness=MASK_THICKNESS,
        dilate_size=DILATE_SIZE,
    )

    touched_local_indices, isolated_local_indices, pair_results = find_touched_closed_contours(
        closed_contours,
        dilated_masks,
        min_overlap_pixels=MIN_OVERLAP_PIXELS,
    )

    touched_closed_contours = [closed_contours[idx] for idx in sorted(touched_local_indices)]
    isolated_closed_contours = [closed_contours[idx] for idx in isolated_local_indices]

    draw_contours(binary, closed_contours, OUTPUT_CLOSED_CONTOURS, label_prefix="C")
    draw_contours(binary, touched_closed_contours, OUTPUT_TOUCHED_CLOSED_CONTOURS, label_prefix="T")
    draw_contours(binary, isolated_closed_contours, OUTPUT_ISOLATED_CLOSED_CONTOURS, label_prefix="I")

    print(f"Input: {INPUT_PATH}")
    print(f"Tong so contour: {len(contours)}")
    print(f"So contour khep kin (outer): {len(closed_contours)}")
    print(f"So contour khep kin bi cham: {len(touched_closed_contours)}")
    print(f"So cap contour khep kin cham nhau: {len(pair_results)}")
    print(f"So contour khep kin doc lap: {len(isolated_closed_contours)}")
    print(f"Da luu contour khep kin: {OUTPUT_CLOSED_CONTOURS}")
    print(f"Da luu contour khep kin bi cham: {OUTPUT_TOUCHED_CLOSED_CONTOURS}")
    print(f"Da luu contour khep kin doc lap: {OUTPUT_ISOLATED_CLOSED_CONTOURS}")


if __name__ == "__main__":
    main()
