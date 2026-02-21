from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import numpy as np
from PIL import Image
import io
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = FastAPI(title="Car Recognition API")

# تحميل الموديل
model = tf.keras.models.load_model("model/car_model.keras")

# ⚠️ لازم نفس ترتيب التدريب
classes = [
    'Audi',
    'Hyundai Creta',
    'Mahindra Scorpio',
    'Rolls Royce',
    'Swift',
    'Tata Safari',
    'Toyota Innova'
]

@app.get("/")
def root():
    return {"message": "Car Recognition API is running"}

@app.post("/predict")
async def predict_car(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))

    # نفس المعالجة المستخدمة في التدريب
    img_array = np.array(image)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    return {
        "predicted_class": classes[class_index],
        "confidence": round(confidence * 100, 2),
        "message": f"تنبؤ النموذج: {classes[class_index]} بنسبة {round(confidence * 100, 2)}%"
    }
