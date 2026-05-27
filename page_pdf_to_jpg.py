import os
import tkinter as tk
from tkinter import filedialog
from base import (
    load_icon,
    UPLOAD_ICON_SIZE,
    UPLOAD_HEIGHT
)
from process_pdf import pdf_to_jpg

try:
    from tkinterdnd2 import DND_FILES
except ImportError:
    DND_FILES = None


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
    file_name_var = tk.StringVar(value="")
    selected_pdf_path = tk.StringVar(value="")
    drag_enabled = tk.BooleanVar(value=False)

    icon_upload = load_icon("images/icon_upload.png", UPLOAD_ICON_SIZE)
    icon_pdf_color = load_icon("images/icon_pdf_color.png", 58)

    upload_frame = tk.Frame(page, bg="#f8fbff", height=UPLOAD_HEIGHT)
    upload_frame.pack(fill="x", padx=18, pady=18)
    upload_frame.pack_propagate(False)

    canvas = tk.Canvas(upload_frame, bg="#f8fbff", highlightthickness=0)
    canvas.pack(fill="both", expand=True)

    def show_path_of_file(path_of_file):
        selected_path = path_of_file or ""
        selected_pdf_path.set(selected_path)

        if selected_path:
            file_name_var.set(os.path.basename(selected_path))
            if not file_info_frame.winfo_ismapped():
                file_info_frame.pack(side="left", anchor="w")
        else:
            file_name_var.set("")
            if file_info_frame.winfo_ismapped():
                file_info_frame.pack_forget()

    def choose_file(_event=None):
        selected_path = filedialog.askopenfilename(
            title="Choose PDF file",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        if selected_path:
            show_path_of_file(selected_path)

    def normalize_dropped_path(raw_data):
        # DND payload can contain wrapped braces and multiple files.
        if not raw_data:
            return ""
        paths = page.tk.splitlist(raw_data)
        for path in paths:
            clean_path = path.strip().strip("{}")
            if clean_path.lower().endswith(".pdf"):
                return clean_path
        return ""

    def on_drop(event):
        dropped_path = normalize_dropped_path(event.data)
        if dropped_path:
            show_path_of_file(dropped_path)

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
            text=(
                "Drop PDF here" if drag_enabled.get()
                else "Maximum file size: 50MB"
            ),
            fill="#1f2937",
            font=("Segoe UI", 10)
        )

    canvas.bind("<Configure>", draw_ui)
    canvas.bind("<Button-1>", choose_file)
    if DND_FILES:
        try:
            canvas.drop_target_register(DND_FILES)
            canvas.dnd_bind("<<Drop>>", on_drop)
            drag_enabled.set(True)
            draw_ui()
        except tk.TclError:
            # tkdnd runtime is not initialized on current Tk root.
            drag_enabled.set(False)

    action_frame = tk.Frame(page, bg="#f8fafc")
    action_frame.pack(fill="x", padx=18, pady=(0, 8))

    file_info_frame = tk.Frame(action_frame, bg="#f8fafc")

    icon_label = tk.Label(
        file_info_frame,
        image=icon_pdf_color,
        bg="#f8fafc"
    )
    icon_label.pack(side="left")
    icon_label.image = icon_pdf_color

    name_label = tk.Label(
        file_info_frame,
        textvariable=file_name_var,
        bg="#f8fafc",
        fg="#111827",
        font=("Segoe UI", 12, "bold")
    )
    name_label.pack(side="left", padx=(0, 0))

    def on_export_jpg():
        # TODO: Add export-to-JPG logic.
        if selected_pdf_path.get():
            pdf_to_jpg(selected_pdf_path.get())

    export_button = tk.Button(
        action_frame,
        text="Export JPG",
        command=on_export_jpg,
        bg="#2563eb",
        fg="white",
        activebackground="#1d4ed8",
        activeforeground="white",
        font=("Segoe UI", 11, "bold"),
        bd=0,
        relief="flat",
        padx=18,
        pady=10,
        cursor="hand2"
    )
    export_button.pack(side="right")

    return page
