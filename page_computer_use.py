import tkinter as tk


def create_page_computer_use(parent):
    page = tk.Frame(parent, bg="#f8fafc")

    label = tk.Label(
        page,
        text="page_computer_use",
        bg="#f8fafc",
        fg="#111827",
        font=("Segoe UI", 18, "bold")
    )
    label.pack(expand=True)

    return page
