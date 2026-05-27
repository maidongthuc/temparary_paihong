from PIL import Image, ImageTk

SIDEBAR_WIDTH = 220
SIDEBAR_COLLAPSED_WIDTH = 88
UPLOAD_HEIGHT = 200
UPLOAD_ICON_SIZE = 64
MENU_ICON_SIZE = 24
SIDEBAR_BG = "white"
SIDEBAR_HOVER_BG = "#f3f4f6"
SIDEBAR_PRESS_BG = "#e5e7eb"
SIDEBAR_SELECTED_BG = "#f3f4f6"

def load_icon(path, target_size):
    image = Image.open(path).convert("RGBA")
    image.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(image)