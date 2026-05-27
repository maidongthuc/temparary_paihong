from pdf2image import convert_from_path
from pathlib import Path
from datetime import datetime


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
        images = convert_from_path(pdf_path)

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


if __name__ == "__main__":

    pdf_file = "pdf_1.pdf"

    jpg_files = pdf_to_jpg(pdf_file)

    print("Generated JPG files:")

    path_image = jpg_files[0]
    print(path_image)