import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load your trained model
model = load_model("my_model_1.h5")

# Class names – dog and cat breeds
class_names = [
    'Abyssinian_cat', 'American_Bobtail_cat', 'American_Shorthair_cat', 'Australian_Terrier_dog', 'Beagle_dog', 'Bengal_cat',
    'Bernese_Mountain_dog', 'Birman_cat', 'Bombay_cat', 'Boxer_dog', 'British_Shorthair_cat', 'Cocker_Spaniel_dog',
    'Doberman_dog', 'Egyptian_Mau_cat', 'English_Springer_dog', 'French_Bulldog_dog', 'German_Shepherd_dog',
    'German_Shorthaired_dog', 'Golden_Retriever_dog', 'Great_Dane_dog', 'Himalayan_cat', 'Labrador_Retriever_dog',
    'Maine_Coon_cat', 'Miniature_Schnauzer_dog', 'Norwegian_Forest_cat', 'Pembroke_dog', 'Persian_cat', 'Poodle_dog',
    'Ragdoll_cat', 'Rottweiler_dog', 'Russian_Blue_cat', 'Scottish_Fold_cat', 'Shih_Tzu_dog', 'Siamese_cat',
    'Siberian_Husky_dog', 'Snowshoe_cat', 'Sphynx_cat', 'Turkish_Angora_cat', 'Tuxedo_cat', 'Yorkshire_Terrier_dog'
]

# Prediction function – return top 2 predictions
def predict_top_2(image):
    image = image.resize((299, 299))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    prediction = model.predict(image)[0]
    top_2_indices = prediction.argsort()[-2:][::-1]  # Top 2 indices
    results = {class_names[i].replace('_', ' '): float(prediction[i]) for i in top_2_indices}
    return results

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("# 🐾 Pet Breed Classifier")
    gr.Markdown("Upload an image of a cat or dog to predict its breed. Supports 40 common breeds of cats and dogs.")

    with gr.Accordion("📋 View All Trained Breeds", open=False):
        gr.Textbox("\n".join([name.replace('_', ' ') for name in class_names]), lines=15, label="Trained Breeds", interactive=False)

    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload an Image")
        label_output = gr.Label(num_top_classes=2, label="Top 2 Predicted Breeds")

    image_input.change(fn=predict_top_2, inputs=image_input, outputs=label_output)

demo.launch()
