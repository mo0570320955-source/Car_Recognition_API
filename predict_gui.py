import os
import random
import tensorflow as tf
import numpy as np
from tkinter import *
from PIL import Image, ImageTk

# =========================
# المسارات
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "car_model.keras")
TEST_FOLDER = os.path.join(BASE_DIR, "dataset", "test")

# =========================
# تحميل الموديل
# =========================
model = tf.keras.models.load_model(MODEL_PATH)

class_names = [
    'Audi',
    'Hyundai Creta',
    'Mahindra Scorpio',
    'Rolls Royce',
    'Swift',
    'Tata Safari',
    'Toyota Innova'
]


IMG_SIZE = 224

# =========================
# التنبؤ
# =========================
def predict_image(image_path):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    img = tf.expand_dims(img, axis=0)

    preds = model.predict(img, verbose=0)
    class_index = np.argmax(preds)
    confidence = float(preds[0][class_index])

    return class_names[class_index], confidence


# =========================
# جمع الصور
# =========================
def get_all_images():
    image_paths = []
    for class_name in os.listdir(TEST_FOLDER):
        class_path = os.path.join(TEST_FOLDER, class_name)
        if os.path.isdir(class_path):
            for img in os.listdir(class_path):
                image_paths.append(os.path.join(class_path, img))
    return image_paths


all_images = get_all_images()

# =========================
# تحديث الصور
# =========================
def refresh_images():

    for widget in frame.winfo_children():
        widget.destroy()

    selected_images = random.sample(all_images, 10)

    correct = 0

    for i, image_path in enumerate(selected_images):

        true_class = os.path.basename(os.path.dirname(image_path))
        pred_class, conf = predict_image(image_path)

        if pred_class == true_class:
            color = "green"
            correct += 1
        else:
            color = "red"

        img = Image.open(image_path)
        img = img.resize((180, 120))
        img_display = ImageTk.PhotoImage(img)

        img_label = Label(frame, image=img_display)
        img_label.image = img_display
        img_label.grid(row=i//5*2, column=i%5, padx=10, pady=5)

        text_label = Label(
            frame,
            text=f"الحقيقية: {true_class}\n"
                 f"تنبؤ النموذج: {pred_class}\n"
                 f"نسبة الثقة: {round(conf*100,1)}%",
            font=("Arial", 9, "bold"),
            fg=color
        )
        text_label.grid(row=i//5*2+1, column=i%5)

    accuracy = (correct / 10) * 100
    accuracy_label.config(text=f"🎯 دقة هذه الجولة: {accuracy:.1f}%")

# =========================
# الواجهة
# =========================
root = Tk()
root.title("Car Prediction Dashboard")
root.geometry("1150x650")

title_label = Label(root, text="نظام التعرف على السيارات", font=("Arial", 18, "bold"))
title_label.pack(pady=10)

accuracy_label = Label(root, text="", font=("Arial", 14))
accuracy_label.pack()

refresh_btn = Button(root, text="🔄 تحديث 10 صور جديدة", command=refresh_images, font=("Arial", 14))
refresh_btn.pack(pady=15)

frame = Frame(root)
frame.pack()

refresh_images()

root.mainloop()
