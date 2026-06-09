from pdf2image import convert_from_path
from pathlib import Path


def pdf_to_png(pdf_path: str) -> list[str]:
    try:
        # Create output folder
        output_folder = Path("output")
        output_folder.mkdir(parents=True, exist_ok=True)

        # Convert PDF to images
        images = convert_from_path(pdf_path)

        output_paths = []

        # Save each page
        for index, image in enumerate(images, start=1):

            image_name = (
                f"page_{index}.png"
            )

            output_path = output_folder / image_name

            image.save(output_path, "PNG")

            output_paths.append(str(output_path))

        return output_paths

    except Exception as error:
        print(f"[ERROR] PDF to PNG conversion failed: {error}")
        return []


if __name__ == "__main__":

    pdf_file = "pdf_1.pdf"

    png_files = pdf_to_png(pdf_file)

    print("Generated PNG files:")

    path_image = png_files[0]
    print(path_image)