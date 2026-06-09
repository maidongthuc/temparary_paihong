from PIL import Image

def convert_to_8bit_p_color(input_path, output_path, dither=False):
    """
    Chuyển ảnh thường (RGB/RGBA/...) sang ảnh 8-bit P color (palette, tối đa 256 màu).

    Args:
        input_path (str): đường dẫn ảnh gốc
        output_path (str): đường dẫn ảnh lưu ra
        dither (bool): bật/tắt dithering
    """
    img = Image.open(input_path)

    # Dùng adaptive palette để giữ màu tốt hơn
    img_p = img.convert(
        mode="P",
        palette=Image.Palette.ADAPTIVE,
        colors=256,
        dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    )

    img_p.save(output_path)

convert_to_8bit_p_color("downsized_output_2.jpg", "output_8bit_p.png", dither=False)
