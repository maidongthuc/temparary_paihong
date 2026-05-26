import tkinter as tk
from PIL import Image, ImageTk

from page_computer_use import create_page_computer_use
from page_pdf_to_jpg import create_page_pdf_to_jpg

root = tk.Tk()
root.title("File Uploader")
root.geometry("1300x650")
root.configure(bg="#f8fafc")

SIDEBAR_WIDTH = 220
SIDEBAR_COLLAPSED_WIDTH = 88
UPLOAD_HEIGHT = 200
UPLOAD_ICON_SIZE = 64
MENU_ICON_SIZE = 24
SIDEBAR_BG = "white"
SIDEBAR_HOVER_BG = "#f3f4f6"
SIDEBAR_PRESS_BG = "#e5e7eb"
SIDEBAR_SELECTED_BG = "#f3f4f6"

sidebar_expanded = True
pages = {}
page_buttons = {}
current_page = None


def load_icon(path, target_size):
    image = Image.open(path).convert("RGBA")
    image.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(image)


def bind_sidebar_hover(button):
    button.config(cursor="hand2", activebackground=SIDEBAR_HOVER_BG)
    button.is_selected = False

    def on_enter(_event):
        if not button.is_selected:
            button.config(bg=SIDEBAR_HOVER_BG)

    def on_leave(_event):
        button.config(bg=SIDEBAR_SELECTED_BG if button.is_selected else SIDEBAR_BG)

    def on_press(_event):
        if not button.is_selected:
            button.config(bg=SIDEBAR_PRESS_BG)

    def on_release(event):
        if button.is_selected:
            button.config(bg=SIDEBAR_SELECTED_BG)
            return
        is_inside = 0 <= event.x < button.winfo_width() and 0 <= event.y < button.winfo_height()
        button.config(bg=SIDEBAR_HOVER_BG if is_inside else SIDEBAR_BG)

    button.bind("<Enter>", on_enter, add="+")
    button.bind("<Leave>", on_leave, add="+")
    button.bind("<ButtonPress-1>", on_press, add="+")
    button.bind("<ButtonRelease-1>", on_release, add="+")


def apply_sidebar_layout():
    if sidebar_expanded:
        sidebar_frame.config(width=SIDEBAR_WIDTH)

        toggle_sidebar_button.pack_forget()
        toggle_sidebar_button.pack(side="right")

        pdf_to_jpg_button.config(text="PDF to JPG", anchor="w", padx=12, pady=10, compound="left")
        computer_use_button.config(text="Computer use", anchor="w", padx=12, pady=10, compound="left")

        pdf_to_jpg_button.pack_configure(fill="x", padx=12, pady=5, ipady=0)
        computer_use_button.pack_configure(fill="x", padx=12, pady=5, ipady=0)
    else:
        sidebar_frame.config(width=SIDEBAR_COLLAPSED_WIDTH)

        toggle_sidebar_button.pack_forget()
        toggle_sidebar_button.pack(anchor="center")

        pdf_to_jpg_button.config(text="", anchor="center", padx=12, pady=10, compound="left")
        computer_use_button.config(text="", anchor="center", padx=12, pady=10, compound="left")

        pdf_to_jpg_button.pack_configure(fill="x", padx=12, pady=5, ipady=10)
        computer_use_button.pack_configure(fill="x", padx=12, pady=5, ipady=10)


def toggle_sidebar():
    global sidebar_expanded
    sidebar_expanded = not sidebar_expanded
    apply_sidebar_layout()


def show_page(page_name):
    global current_page
    page = pages.get(page_name)
    if page is None:
        return

    for item in pages.values():
        item.pack_forget()

    page.pack(fill="both", expand=True)
    current_page = page_name
    update_sidebar_selection()


def update_sidebar_selection():
    for name, button in page_buttons.items():
        is_selected = name == current_page
        button.is_selected = is_selected
        button.config(bg=SIDEBAR_SELECTED_BG if is_selected else SIDEBAR_BG)


icon_upload = load_icon(r"images\icon_upload.png", UPLOAD_ICON_SIZE)
icon_sidebar = load_icon(r"images\icon_sidebar.png", MENU_ICON_SIZE)
icon_pdf = load_icon(r"images\icon_pdf.png", MENU_ICON_SIZE)
icon_computer = load_icon(r"images\icon_computer.png", MENU_ICON_SIZE)

main_container = tk.Frame(root, bg="#f8fafc")
main_container.pack(fill="both", expand=True)

sidebar_frame = tk.Frame(main_container, bg="white", width=SIDEBAR_WIDTH)
sidebar_frame.pack(side="left", fill="y")
sidebar_frame.pack_propagate(False)

sidebar_divider = tk.Frame(main_container, bg="#e5e7eb", width=1)
sidebar_divider.pack(side="left", fill="y")

sidebar_header = tk.Frame(sidebar_frame, bg="white")
sidebar_header.pack(fill="x", padx=8, pady=(8, 4))

toggle_sidebar_button = tk.Button(
    sidebar_header,
    image=icon_sidebar,
    command=toggle_sidebar,
    bg="white",
    activebackground="#f3f4f6",
    bd=0,
    relief="flat",
    highlightthickness=0,
    padx=10,
    pady=10
)
toggle_sidebar_button.pack(side="right")

pdf_to_jpg_button = tk.Button(
    sidebar_frame,
    text="PDF to JPG",
    image=icon_pdf,
    command=lambda: show_page("pdf_to_jpg"),
    compound="left",
    bg="white",
    fg="#111827",
    activebackground="#f3f4f6",
    activeforeground="#111827",
    bd=0,
    relief="flat",
    highlightthickness=0,
    font=("Segoe UI", 11, "bold")
)
pdf_to_jpg_button.pack(fill="x", padx=12, pady=(12, 8))

computer_use_button = tk.Button(
    sidebar_frame,
    text="Computer use",
    image=icon_computer,
    command=lambda: show_page("computer_use"),
    compound="left",
    bg="white",
    fg="#111827",
    activebackground="#f3f4f6",
    activeforeground="#111827",
    bd=0,
    relief="flat",
    highlightthickness=0,
    font=("Segoe UI", 11, "bold")
)
computer_use_button.pack(fill="x", padx=12)

for sidebar_button in (toggle_sidebar_button, pdf_to_jpg_button, computer_use_button):
    bind_sidebar_hover(sidebar_button)

page_buttons = {
    "pdf_to_jpg": pdf_to_jpg_button,
    "computer_use": computer_use_button,
}

content_frame = tk.Frame(main_container, bg="#f8fafc")
content_frame.pack(side="left", fill="both", expand=True)

pages["pdf_to_jpg"] = create_page_pdf_to_jpg(content_frame, icon_upload, UPLOAD_HEIGHT)
pages["computer_use"] = create_page_computer_use(content_frame)

show_page("pdf_to_jpg")
apply_sidebar_layout()

root.mainloop()
