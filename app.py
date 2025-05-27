import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load your trained model
model = load_model("model_Xception_Adam (1).h5")

# Your actual class names
class_names = [
    "Tuxedo", "Sphunx", "Siamese", "Russian Blue", "Ragdoll",
    "Persian", "Maine Coon", "Egyptian Mau", "British Shorthair", "Bombay",
    "Birman", "Bengal", "American Shorthair", "American Bobtail", "Abyssinian"
]

# Define prediction function
def predict_cat_breed(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    prediction = model.predict(image)[0]
    top_index = np.argmax(prediction)
    breed = class_names[top_index]
    confidence = prediction[top_index]
    return f"Prediction: {breed} ({confidence * 100:.2f}%)"

# Launch the app
gr.Interface(
    fn=predict_cat_breed,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="🐱 Cat Breed Classifier",
    description="Upload a cat image to predict its breed. Supports 15 breeds including Tuxedo, Siamese, Persian, and more."
).launch()
