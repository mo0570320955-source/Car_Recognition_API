import os
import tensorflow as tf
import numpy as np

# =========================
# المسار الأساسي للمشروع
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================
# مسار الموديل
# =========================
MODEL_PATH = os.path.join(BASE_DIR, "model", "car_model.keras")

# =========================
# التحقق من وجود الموديل
# =========================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ الموديل غير موجود:\n{MODEL_PATH}")

# تحميل الموديل
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ تم تحميل الموديل بنجاح!")

# =========================
# أسماء الفئات (يجب أن تطابق مجلدات التدريب)
# =========================
class_names = [
    "Audi",
    "Hyundai Creta",
    "Mahindra Scorpio",
    "Rolls Royce",
    "Swift",
    "Tata Safari",
    "Toyota Innova"
]

IMG_SIZE = 224

# =========================
# دالة التنبؤ
# =========================
def predict_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ الصورة غير موجودة:\n{image_path}")

    # قراءة الصورة
    img = tf.io.read_file(image_path)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))

    # لو استخدمت MobileNetV2 في التدريب
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)

    img = tf.expand_dims(img, axis=0)

    # التنبؤ
    preds = model.predict(img, verbose=0)

    class_index = np.argmax(preds)
    confidence = float(preds[0][class_index])

    return class_names[class_index], confidence


# =========================
# تشغيل البرنامج
# =========================
if __name__ == "__main__":

    print("\n🚀 أدخل مسار الصورة بالكامل:")
    image_path = input("👉 ")

    try:
        pred_class, conf = predict_image(image_path)

        print("\n📸 الصورة:", image_path)
        print("🚗 التصنيف:", pred_class)
        print(f"📊 نسبة الثقة: {round(conf * 100, 2)}%")

    except Exception as e:
        print("\n❌ حدث خطأ:")
        print(e)
