import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load your trained model
model = load_model("my_xception_model.h5")

# Updated class names – dogs and cats
class_names = [
    'Abyssinian_cat', 'American_Bobtail_cat', 'American_Shorthair_cat', 'Australian_Terrier_dog', 'Beagle_dog', 'Bengal_cat',
    'Bernese_Mountain_dog', 'Birman_cat', 'Bombay_cat', 'Boxer_dog', 'British_Shorthair_cat', 'Cocker_Spaniel_dog',
    'Doberman_dog', 'Egyptian_Mau_cat', 'English_Springer_dog', 'French_Bulldog_dog', 'German_Shepherd_dog',
    'German_Shorthaired_dog', 'Golden_Retriever_dog', 'Great_Dane_dog', 'Himalayan_cat', 'Labrador_Retriever_dog',
    'Maine_Coon_cat', 'Miniature_Schnauzer_dog', 'Norwegian_Forest_cat', 'Pembroke_dog', 'Persian_cat', 'Poodle_dog',
    'Ragdoll_cat', 'Rottweiler_dog', 'Russian_Blue_cat', 'Scottish_Fold_cat', 'Shih_Tzu_dog', 'Siamese_cat',
    'Siberian_Husky_dog', 'Snowshoe_cat', 'Sphynx_cat', 'Turkish_Angora_cat', 'Tuxedo_cat', 'Yorkshire_Terrier_dog'
]

# Define prediction function
def predict_breed(image):
    image = image.resize((299, 299))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    prediction = model.predict(image)[0]
    top_index = np.argmax(prediction)
    breed = class_names[top_index]
    confidence = prediction[top_index]
    return f"Prediction: {breed.replace('_', ' ')} ({confidence * 100:.2f}%)"

# Launch the updated app
gr.Interface(
    fn=predict_breed,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="🐾 Pet Breed Classifier",
    description="Upload an image of a cat or dog to predict its breed. Supports 40 common breeds of cats and dogs."
).launch()
