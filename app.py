import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

# Load your trained model
model = tf.keras.models.load_model("cat_breed_model.h5")

# Replace with your real class names
class_names = ['Abyssinian', 'Bengal', 'Birman', ..., 'Siamese']

def predict_cat_breed(img):
    img = img.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_idx = np.argmax(prediction)
    breed = class_names[predicted_idx]
    confidence = float(np.max(prediction))

    return f"{breed} ({confidence*100:.2f}%)"

# Gradio interface
iface = gr.Interface(
    fn=predict_cat_breed,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Cat Breed Classifier",
    description="Upload a cat image to classify the breed."
)

iface.launch()
