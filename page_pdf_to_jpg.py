import tkinter as tk
from base import (
    load_icon, 
    UPLOAD_ICON_SIZE,
    UPLOAD_HEIGHT
)

def create_rounded_rectangle(canvas_widget, x1, y1, x2, y2, radius=18, **kwargs):
    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    points = [
        x1 + radius, y1,
        x2 - radius, y1,
        x2, y1,
        x2, y1 + radius,
        x2, y2 - radius,
        x2, y2,
        x2 - radius, y2,
        x1 + radius, y2,
        x1, y2,
        x1, y2 - radius,
        x1, y1 + radius,
        x1, y1
    ]
    return canvas_widget.create_polygon(points, smooth=True, splinesteps=36, **kwargs)


def create_page_pdf_to_jpg(parent):
    page = tk.Frame(parent, bg="#f8fafc")

    icon_upload = load_icon("images/icon_upload.png", UPLOAD_ICON_SIZE)

    upload_frame = tk.Frame(page, bg="#f8fbff", height=UPLOAD_HEIGHT)
    upload_frame.pack(fill="x", padx=18, pady=18)
    upload_frame.pack_propagate(False)

    canvas = tk.Canvas(upload_frame, bg="#f8fbff", highlightthickness=0)
    canvas.pack(fill="both", expand=True)

    def draw_ui(event=None):
        canvas.delete("all")

        w = canvas.winfo_width()
        h = canvas.winfo_height()

        create_rounded_rectangle(
            canvas,
            10, 10, w - 10, h - 10,
            radius=24,
            fill="#eaf4ff",
            outline="#3b82f6",
            width=2
        )

        cx = w // 2
        icon_h = icon_upload.height()
        gap_icon_to_title = 20
        gap_title_to_subtitle = 28
        title_h = 22

        block_h = icon_h + gap_icon_to_title + title_h + gap_title_to_subtitle
        top = (h - block_h) // 2

        icon_y = top + icon_h // 2
        title_y = top + icon_h + gap_icon_to_title + title_h // 2
        subtitle_y = title_y + gap_title_to_subtitle

        canvas.create_image(cx, icon_y, image=icon_upload)
        canvas.create_text(
            cx, title_y,
            text="Drag and drop or click to upload",
            fill="#111827",
            font=("Segoe UI", 16, "bold")
        )
        canvas.create_text(
            cx, subtitle_y,
            text="Maximum file size: 50MB",
            fill="#1f2937",
            font=("Segoe UI", 10)
        )

    canvas.bind("<Configure>", draw_ui)

    return page
