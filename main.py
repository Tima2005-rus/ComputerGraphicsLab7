import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from scipy.signal import convolve2d


# === ФИЛЬТРЫ ===

kernel_fnl2 = np.array([
    [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, -1, -2, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, -1, 0, 4, 6, 4, 0, -1, 0, 1],
    [1, 0, -2, 0, 6, 10, 6, 0, -2, 0, 1],
    [1, 0, -1, 0, 4, 6, 4, 0, -1, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, -1, -2, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
], dtype=float)
kernel_fnl2 /= np.sum(np.abs(kernel_fnl2))

kernel_fnl3 = np.array([
    [0, 1, 2, 1, 0],
    [1, 6, 10, 6, 1],
    [2, 10, 16, 10, 2],
    [1, 6, 10, 6, 1],
    [0, 1, 2, 1, 0]
], dtype=float)
kernel_fnl3 /= np.sum(kernel_fnl3)

kernel_log = np.array([
    [-1, -2, -3, -2, -1],
    [-2,  0,  4,  0, -2],
    [-3,  4, 16,  4, -3],
    [-2,  0,  4,  0, -2],
    [-1, -2, -3, -2, -1]
], dtype=float)


# === ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ===

def apply_filter(img_arr, kernel):
    """Применение свёрточного фильтра ко всем каналам изображения"""
    result = np.zeros_like(img_arr)
    for c in range(3):
        result[:, :, c] = convolve2d(img_arr[:, :, c], kernel, mode='same', boundary='symm')
    return np.clip(result, 0, 255).astype(np.uint8)


def rgb_to_hsv(arr):
    return np.array(Image.fromarray(arr, 'RGB').convert('HSV'))


def hsv_to_rgb(arr):
    return np.array(Image.fromarray(arr, 'HSV').convert('RGB'))


def show_image_on(label, image_array, title):
    """Отобразить изображение в указанном Label"""
    if image_array is None:
        return
    img = Image.fromarray(image_array)
    img.thumbnail((300, 300))
    img_tk = ImageTk.PhotoImage(img)
    label.config(image=img_tk)
    label.image = img_tk
    label.master.children['title'].config(text=title)


# === ОБРАБОТЧИКИ ===

def load_image():
    global img_array, img_original
    path = filedialog.askopenfilename(filetypes=[("Изображения", "*.jpg;*.png;*.bmp")])
    if not path:
        return
    img_original = Image.open(path).convert('RGB')
    img_array = np.array(img_original)
    show_image_on(label_original_img, img_array, "Исходное изображение")


def do_lowpass():
    global lowpass_img
    if img_array is None:
        messagebox.showwarning("Ошибка", "Сначала загрузите изображение!")
        return
    h, w, _ = img_array.shape
    left = img_array[:, :w // 2]
    right = img_array[:, w // 2:]
    left_fnl = apply_filter(left, kernel_fnl2)
    right_fnl = apply_filter(right, kernel_fnl3)
    lowpass_img = np.hstack((left_fnl, right_fnl))
    show_image_on(label_low_img, lowpass_img, "Задание 1 (ФНЧ)")


def do_highpass():
    global highpass_img
    if img_array is None:
        messagebox.showwarning("Ошибка", "Сначала загрузите изображение!")
        return
    h, w, _ = img_array.shape
    hsv = rgb_to_hsv(img_array)
    hsv_left = hsv[:, :w // 2].copy()
    hsv_right = hsv[:, w // 2:].copy()

    # левая половина: H и V
    for ch in [0, 2]:
        hsv_left[:, :, ch] = convolve2d(hsv_left[:, :, ch], kernel_log, mode='same', boundary='symm')
    # правая половина: H и S
    for ch in [0, 1]:
        hsv_right[:, :, ch] = convolve2d(hsv_right[:, :, ch], kernel_log, mode='same', boundary='symm')

    hsv_combined = np.hstack((hsv_left, hsv_right))
    highpass_img = hsv_to_rgb(np.clip(hsv_combined, 0, 255).astype(np.uint8))
    show_image_on(label_high_img, highpass_img, "Задание 2 (ФВЧ)")


def save_lowpass():
    if lowpass_img is None:
        messagebox.showwarning("Ошибка", "Сначала выполните задание 1!")
        return
    path = filedialog.asksaveasfilename(defaultextension=".jpg", filetypes=[("JPEG", "*.jpg")])
    if path:
        Image.fromarray(lowpass_img).save(path)
        messagebox.showinfo("Сохранено", "Результат задания 1 сохранён!")


def save_highpass():
    if highpass_img is None:
        messagebox.showwarning("Ошибка", "Сначала выполните задание 2!")
        return
    path = filedialog.asksaveasfilename(defaultextension=".jpg", filetypes=[("JPEG", "*.jpg")])
    if path:
        Image.fromarray(highpass_img).save(path)
        messagebox.showinfo("Сохранено", "Результат задания 2 сохранён!")


# === ГЛАВНОЕ ОКНО ===

root = tk.Tk()
root.title("Фильтрация изображений — Вариант 11")
root.geometry("1000x700")
root.resizable(False, False)

frame_buttons = tk.Frame(root)
frame_buttons.pack(pady=10)

btn_load = tk.Button(frame_buttons, text="Загрузить изображение", command=load_image, width=25)
btn_load.grid(row=0, column=0, padx=10)

btn_low = tk.Button(frame_buttons, text="Задание 1 (ФНЧ)", command=do_lowpass, width=18)
btn_low.grid(row=0, column=1, padx=10)

btn_high = tk.Button(frame_buttons, text="Задание 2 (ФВЧ)", command=do_highpass, width=18)
btn_high.grid(row=0, column=2, padx=10)

btn_save_low = tk.Button(frame_buttons, text="Сохранить результат 1", command=save_lowpass, width=20)
btn_save_low.grid(row=0, column=3, padx=10)

btn_save_high = tk.Button(frame_buttons, text="Сохранить результат 2", command=save_highpass, width=20)
btn_save_high.grid(row=0, column=4, padx=10)

# === ОБЛАСТИ ДЛЯ КАРТИНОК ===

frame_images = tk.Frame(root)
frame_images.pack(pady=10)

def make_image_frame(parent, title_text):
    frame = tk.Frame(parent, padx=10, pady=5)
    lbl_title = tk.Label(frame, text=title_text, name="title", font=("Arial", 12))
    lbl_title.pack()
    lbl_img = tk.Label(frame, bg="gray", width=300, height=300)
    lbl_img.pack()
    frame.pack(side=tk.LEFT, padx=10)
    return lbl_img

label_original_img = make_image_frame(frame_images, "Исходное изображение")
label_low_img = make_image_frame(frame_images, "Задание 1 (ФНЧ)")
label_high_img = make_image_frame(frame_images, "Задание 2 (ФВЧ)")

# === ПЕРЕМЕННЫЕ ===
img_array = None
img_original = None
lowpass_img = None
highpass_img = None

root.mainloop()
