import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from Codec import compress_color, decompress_color
from SaveAndLoad import save_pifs, load_pifs


IMG_SIZE = (512, 512)
PREVIEW_SIZE = (180, 180)

QUALITY = {
    "Высокое (медленнее)": (0.0002, 0.0004),
    "Среднее": (0.001, 0.002),
    "Быстрое (меньше файл)": (0.003, 0.005),
}
SCALE = {
    "1x (Оригинальное)": (1.0, 20),
    "2x (Увеличенное 2x)": (2.0, 25),
    "4x (Увеличенное 4x)": (4.0, 30),
}

IMAGE_TYPES = [("Изображения", "*.png *.jpg *.jpeg *.bmp *.gif"), ("Все файлы", "*.*")]
PIFS_TYPES = [("PIFS файлы", "*.pifs"), ("Все файлы", "*.*")]


class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.geometry("640x600")
        self.root.title("Fractal coder")

        self.in_path = ""
        self.out_path = ""
        self.photos = []

        self.show_menu()

    def run(self):
        self.root.mainloop()

    def clear_window(self):
        for widget in self.root.winfo_children():
            widget.destroy()
        self.photos.clear()

    def show_image(self, parent, caption, array):
        box = tk.Frame(parent)
        box.pack(side="left", padx=10)
        tk.Label(box, text=caption).pack()
        photo = ImageTk.PhotoImage(Image.fromarray(array).resize(PREVIEW_SIZE))
        self.photos.append(photo)
        tk.Label(box, image=photo).pack()

    def show_menu(self):
        self.clear_window()
        tk.Label(self.root, text="Fractal Coder", font=("Arial", 18, "bold")).pack(pady=(35, 5))
        tk.Label(self.root, text="Выберите режим", font=("Arial", 12)).pack(pady=15)
        tk.Button(self.root, text="Сжатие", width=20, height=2, command=self.show_pack).pack(pady=8)
        tk.Button(self.root, text="Разжатие", width=20, height=2, command=self.show_unpack).pack(pady=8)

    def show_pack(self):
        self.in_path = ""
        self.out_path = ""
        self.clear_window()

        tk.Label(self.root, text="Режим: Сжатие", font=("Arial", 14, "bold")).pack(pady=(15, 10))

        def choose_input():
            path = filedialog.askopenfilename(title="Выберите изображение", filetypes=IMAGE_TYPES)
            if path:
                self.in_path = path
                self.out_path = os.path.splitext(path)[0] + ".pifs"
                in_label.config(text=os.path.basename(self.in_path), fg="black")
                out_label.config(text=os.path.basename(self.out_path), fg="black")
                save_button.config(state="normal")
                run_button.config(state="normal")

        def choose_output():
            path = filedialog.asksaveasfilename(title="Сохранить сжатый файл как", defaultextension=".pifs",
                                                initialfile=os.path.basename(self.out_path), filetypes=PIFS_TYPES)
            if path:
                self.out_path = path
                out_label.config(text=os.path.basename(self.out_path), fg="black")

        def compress():
            for widget in preview.winfo_children():
                widget.destroy()
            self.photos.clear()
            status.config(text="Идёт сжатие...", fg="blue")
            self.root.update()

            try:
                thresh, thresh_c = QUALITY[quality.get()]
                img = np.array(Image.open(self.in_path).convert("RGB").resize(IMG_SIZE))
                transforms = compress_color(img, thresh=thresh, thresh_c=thresh_c)
                save_pifs(self.out_path, transforms, img_shape=IMG_SIZE)

                loaded, _ = load_pifs(self.out_path)
                result = decompress_color(loaded, scale=1.0, num_iterations=20)
            except Exception as error:
                status.config(text="Ошибка сжатия", fg="red")
                messagebox.showerror("Ошибка сжатия", str(error))
                return

            size = os.path.getsize(self.out_path) / 1024
            source_size = os.path.getsize(self.in_path) / 1024
            status.config(text=f"Готово! Сохранено: {os.path.basename(self.out_path)} — {size:.1f} КБ "
                               f"(исходный файл: {source_size:.1f} КБ)", fg="green")
            self.show_image(preview, "Оригинал (512×512)", img)
            self.show_image(preview, "После сжатия", result)

        row = tk.Frame(self.root)
        row.pack(pady=5, fill="x", padx=20)
        tk.Button(row, text="Выбрать изображение...", width=22, command=choose_input).pack(side="left")
        in_label = tk.Label(row, text="файл не выбран", fg="gray", anchor="w")
        in_label.pack(side="left", padx=10)

        tk.Label(self.root, text="Качество сжатия:").pack(pady=(12, 0))
        quality = ttk.Combobox(self.root, values=list(QUALITY.keys()), state="readonly", width=28)
        quality.set("Высокое (медленнее)")
        quality.pack(pady=5)

        row = tk.Frame(self.root)
        row.pack(pady=5, fill="x", padx=20)
        save_button = tk.Button(row, text="Сохранить как...", width=22, state="disabled", command=choose_output)
        save_button.pack(side="left")
        out_label = tk.Label(row, text="путь не выбран", fg="gray", anchor="w")
        out_label.pack(side="left", padx=10)

        run_button = tk.Button(self.root, text="Сжать", width=15, state="disabled", command=compress)
        run_button.pack(pady=15)
        status = tk.Label(self.root, text="", fg="blue")
        status.pack()
        preview = tk.Frame(self.root)
        preview.pack(pady=10)

        tk.Button(self.root, text="← Назад", width=15, command=self.show_menu).pack(pady=10)

    def show_unpack(self):
        self.in_path = ""
        self.out_path = ""
        self.clear_window()

        tk.Label(self.root, text="Режим: Разжатие", font=("Arial", 14, "bold")).pack(pady=(15, 10))

        def choose_input():
            path = filedialog.askopenfilename(title="Выберите .pifs файл", filetypes=PIFS_TYPES)
            if path:
                self.in_path = path
                self.out_path = os.path.splitext(path)[0] + "_decoded.png"
                in_label.config(text=os.path.basename(self.in_path), fg="black")
                out_label.config(text=os.path.basename(self.out_path), fg="black")
                save_button.config(state="normal")
                run_button.config(state="normal")

        def choose_output():
            path = filedialog.asksaveasfilename(title="Сохранить изображение как", defaultextension=".png",
                                                initialfile=os.path.basename(self.out_path), filetypes=IMAGE_TYPES)
            if path:
                self.out_path = path
                out_label.config(text=os.path.basename(self.out_path), fg="black")

        def decompress():
            for widget in preview.winfo_children():
                widget.destroy()
            self.photos.clear()
            status.config(text=f"Идёт разжатие ({scale.get()})...", fg="blue")
            self.root.update()

            try:
                factor, iterations = SCALE[scale.get()]
                loaded, _ = load_pifs(self.in_path)
                result = decompress_color(loaded, scale=factor, num_iterations=iterations)
                Image.fromarray(result).save(self.out_path)
            except Exception as error:
                status.config(text="Ошибка разжатия", fg="red")
                messagebox.showerror("Ошибка разжатия", str(error))
                return

            height, width, _ = result.shape
            status.config(text=f"Готово! {width}×{height} сохранено в {os.path.basename(self.out_path)}", fg="green")
            self.show_image(preview, f"Результат ({width}×{height})", result)

        row = tk.Frame(self.root)
        row.pack(pady=5, fill="x", padx=20)
        tk.Button(row, text="Выбрать .pifs файл...", width=22, command=choose_input).pack(side="left")
        in_label = tk.Label(row, text="файл не выбран", fg="gray", anchor="w")
        in_label.pack(side="left", padx=10)

        tk.Label(self.root, text="Разрешение / Масштаб:").pack(pady=(12, 0))
        scale = ttk.Combobox(self.root, values=list(SCALE.keys()), state="readonly", width=28)
        scale.set("1x (Оригинальное)")
        scale.pack(pady=5)

        row = tk.Frame(self.root)
        row.pack(pady=5, fill="x", padx=20)
        save_button = tk.Button(row, text="Сохранить как...", width=22, state="disabled", command=choose_output)
        save_button.pack(side="left")
        out_label = tk.Label(row, text="путь не выбран", fg="gray", anchor="w")
        out_label.pack(side="left", padx=10)

        run_button = tk.Button(self.root, text="Разжать", width=15, state="disabled", command=decompress)
        run_button.pack(pady=15)
        status = tk.Label(self.root, text="", fg="blue")
        status.pack()
        preview = tk.Frame(self.root)
        preview.pack(pady=10)

        tk.Button(self.root, text="← Назад", width=15, command=self.show_menu).pack(pady=10)

App().run()