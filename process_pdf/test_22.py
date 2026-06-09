import cv2
import numpy as np


INPUT_PATH = "output_text_mask/binary_threshold_230.png"
OUTPUT_ALL_CONTOURS = "output_text_mask/test_22_all_contours.png"
OUTPUT_TOUCHING_CONTOURS = "output_text_mask/test_22_touching_contours.png"
OUTPUT_TOUCHING_PAIRS = "output_text_mask/test_22_touching_pairs.png"
OUTPUT_TOUCH_POINTS = "output_text_mask/test_22_touch_points.png"

MIN_CONTOUR_AREA = 20
DRAW_THICKNESS = 2
MASK_THICKNESS = 1
DILATE_SIZE = 5
MIN_OVERLAP_PIXELS = 3
MIN_TOUCH_COMPONENT_AREA = 1


def make_color(index):
    """Tao mau co dinh theo index de moi contour co mau khac nhau."""
    return (
        int((37 * index + 80) % 255),
        int((97 * index + 140) % 255),
        int((157 * index + 220) % 255),
    )


def find_full_contours(image_path, min_area=0):
    """
    Tim full contour trong anh binary.

    image_path: duong dan anh binary
    min_area: bo qua contour co dien tich nho hon gia tri nay

    return:
        binary: anh binary sau khi threshold
        contours: danh sach contour tim duoc
    """
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {image_path}")

    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_NONE,
    )

    if min_area > 0:
        contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]

    return binary, contours


def draw_full_contours(binary, contours, output_path):
    """Ve tat ca contour, moi contour 1 mau khac nhau."""
    h, w = binary.shape[:2]
    result = np.zeros((h, w, 3), dtype=np.uint8)

    for idx, cnt in enumerate(contours):
        cv2.drawContours(result, [cnt], -1, make_color(idx), DRAW_THICKNESS)

    cv2.imwrite(output_path, result)
    return result


def contour_to_mask(shape, contour, thickness=1):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=thickness)
    return mask


def build_contour_masks(binary, contours, mask_thickness=1, dilate_size=3):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (dilate_size, dilate_size),
    )

    raw_masks = []
    dilated_masks = []

    for contour in contours:
        raw_mask = contour_to_mask(binary.shape, contour, thickness=mask_thickness)
        dilated_mask = cv2.dilate(raw_mask, kernel, iterations=1)
        raw_masks.append(raw_mask)
        dilated_masks.append(dilated_mask)

    return raw_masks, dilated_masks


def mask_components(mask, min_area=1):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    components = []
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue

        component_mask = np.zeros_like(mask)
        component_mask[labels == label] = 255
        cx, cy = centroids[label]
        components.append(
            {
                "mask": component_mask,
                "area": int(area),
                "center": (int(round(cx)), int(round(cy))),
            }
        )

    return components


def find_touching_contour_pairs(contours, dilated_masks, min_overlap_pixels=1, min_component_area=1):
    pair_results = []
    touching_indices = set()

    for i in range(len(contours)):
        for j in range(i + 1, len(contours)):
            overlap = cv2.bitwise_and(dilated_masks[i], dilated_masks[j])
            overlap_pixels = cv2.countNonZero(overlap)

            if overlap_pixels < min_overlap_pixels:
                continue

            components = mask_components(overlap, min_area=min_component_area)
            if not components:
                continue

            touching_indices.add(i)
            touching_indices.add(j)
            pair_results.append(
                {
                    "pair": (i, j),
                    "overlap_pixels": int(overlap_pixels),
                    "components": components,
                }
            )

    return pair_results, touching_indices


def draw_touching_contours(binary, contours, touching_indices, output_path):
    result = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    for idx in sorted(touching_indices):
        cv2.drawContours(result, [contours[idx]], -1, make_color(idx), DRAW_THICKNESS)

    cv2.imwrite(output_path, result)
    return result


def draw_touching_pairs(binary, contours, pair_results, output_path):
    result = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    for pair_index, pair_info in enumerate(pair_results, start=1):
        i, j = pair_info["pair"]
        color_a = make_color(i)
        color_b = make_color(j)

        cv2.drawContours(result, [contours[i]], -1, color_a, DRAW_THICKNESS)
        cv2.drawContours(result, [contours[j]], -1, color_b, DRAW_THICKNESS)

        for component in pair_info["components"]:
            result[component["mask"] > 0] = (0, 255, 255)
            x, y = component["center"]
            cv2.circle(result, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(
                result,
                str(pair_index),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

    cv2.imwrite(output_path, result)
    return result


def draw_touch_points(binary, pair_results, output_path):
    result = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    for pair_index, pair_info in enumerate(pair_results, start=1):
        for component in pair_info["components"]:
            result[component["mask"] > 0] = (0, 255, 255)
            x, y = component["center"]
            cv2.circle(result, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(
                result,
                str(pair_index),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

    cv2.imwrite(output_path, result)
    return result


def main():
    binary, contours = find_full_contours(INPUT_PATH, min_area=MIN_CONTOUR_AREA)
    raw_masks, dilated_masks = build_contour_masks(
        binary,
        contours,
        mask_thickness=MASK_THICKNESS,
        dilate_size=DILATE_SIZE,
    )
    pair_results, touching_indices = find_touching_contour_pairs(
        contours,
        dilated_masks,
        min_overlap_pixels=MIN_OVERLAP_PIXELS,
        min_component_area=MIN_TOUCH_COMPONENT_AREA,
    )

    draw_full_contours(binary, contours, OUTPUT_ALL_CONTOURS)
    draw_touching_contours(binary, contours, touching_indices, OUTPUT_TOUCHING_CONTOURS)
    draw_touching_pairs(binary, contours, pair_results, OUTPUT_TOUCHING_PAIRS)
    draw_touch_points(binary, pair_results, OUTPUT_TOUCH_POINTS)

    print(f"Input: {INPUT_PATH}")
    print(f"So contour tim duoc: {len(contours)}")
    print(f"So contour co cham nhau: {len(touching_indices)}")
    print(f"So cap contour cham nhau: {len(pair_results)}")
    print(f"Da luu anh full contour: {OUTPUT_ALL_CONTOURS}")
    print(f"Da luu contour cham nhau: {OUTPUT_TOUCHING_CONTOURS}")
    print(f"Da luu tung cap contour cham nhau: {OUTPUT_TOUCHING_PAIRS}")
    print(f"Da luu vung cham/giao: {OUTPUT_TOUCH_POINTS}")


if __name__ == "__main__":
    main()
