import math

def angle_with_horizontal(A, B, signed=True):
    """
    Tính góc của đoạn thẳng AB so với phương ngang (trục Ox, y=0).

    Args:
        A, B: tuple (x, y)
        signed:
            - True  -> trả góc có dấu trong [-180, 180] độ
            - False -> trả góc nhỏ nhất với phương ngang trong [0, 90] độ

    Returns:
        Góc (độ)
    """
    x1, y1 = A
    x2, y2 = B

    dx = x2 - x1
    dy = y2 - y1

    # Trùng điểm -> không xác định góc
    if dx == 0 and dy == 0:
        raise ValueError("A và B trùng nhau, không xác định góc.")

    angle_signed = math.degrees(math.atan2(dy, dx))  # [-180, 180]

    if signed:
        return angle_signed

    # Góc nhỏ nhất so với phương ngang: [0, 90]
    angle = abs(angle_signed) % 180
    if angle > 90:
        angle = 180 - angle
    return angle

A = (2969, 1033)
B = (49, 1565)

print(angle_with_horizontal(A, B, signed=True))   # góc có dấu
print(angle_with_horizontal(A, B, signed=False))  # góc 0..90
