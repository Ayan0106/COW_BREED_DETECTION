import tensorflow as tf
from keras.utils import get_custom_objects
from keras.layers import Layer
from flask import Flask, request, jsonify, render_template
from keras.models import load_model
from keras.preprocessing import image

import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)

# Hardcoded class names based on the Indian Bovine Breeds dataset
CLASS_NAMES = [
    'Alambadi', 'Amritmahal', 'Ayrshire', 'Banni', 'Bargur', 'Bhadawari', 'Brown_Swiss', 'Dangi', 'Deoni', 'Gir', 'Guernsey', 'Hallikar', 'Hariana', 'Holstein_Friesian', 'Jaffrabadi', 'Jersey', 'Kangayam', 'Kankrej', 'Kasargod', 'Kenkatha', 'Kherigarh', 'Khillari', 'Krishna_Valley', 'Malnad_gidda', 'Mehsana', 'Murrah', 'Nagori', 'Nagpuri', 'Nili_Ravi', 'Nimari', 'Ongole', 'Pulikulam', 'Rathi', 'Red_Dane', 'Red_Sindhi', 'Sahiwal', 'Surti', 'Tharparkar', 'Toda', 'Umblachery', 'Vechur'
]

# Set the image size to match the model's input
IMG_SIZE = (224, 224)

# ✅ Define custom LayerScale (needed for ConvNeXt-like models)
class LayerScale(Layer):
    def __init__(self, init_values=1e-5, projection_dim=None, **kwargs):
        super().__init__(**kwargs)
        self.init_values = init_values
        self.projection_dim = projection_dim

    def build(self, input_shape):
        if self.projection_dim is None:
            self.projection_dim = input_shape[-1]
        self.gamma = self.add_weight(
            shape=(self.projection_dim,),
            initializer=tf.keras.initializers.Constant(self.init_values),
            trainable=True,
            name="gamma"
        )

    def call(self, inputs):
        return inputs * self.gamma

# Register custom layer
get_custom_objects().update({"LayerScale": LayerScale})

# Load the model once when the application starts
try:
    MODEL_PATH = 'bovine_breeds_model.h5'
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH, compile=False, custom_objects={"LayerScale": LayerScale})
        print("✅ Model with LayerScale loaded successfully!")
    else:
        print(f"❌ Error: Model file '{MODEL_PATH}' not found. Please ensure it is in the same directory.")
        model = None
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Route for the main page
@app.route('/')
def index():
    return render_template('index.html')

# Preprocessing function to match the model's expected input
def preprocess_image(img_stream):
    img = Image.open(img_stream).resize(IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array / 255.0

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded on the server."}), 500

    if 'file' not in request.files:
        return jsonify({"error": "No image file provided."}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file."}), 400
    
    try:
        img_stream = io.BytesIO(file.read())
        processed_image = preprocess_image(img_stream)

        predictions = model.predict(processed_image)
        predicted_class_index = np.argmax(predictions, axis=1)[0]
        confidence = predictions[0][predicted_class_index]
        predicted_breed = CLASS_NAMES[predicted_class_index]

        return jsonify({
            'breed': predicted_breed,
            'confidence': float(confidence)
        })

    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({"error": "An internal error occurred during prediction."}), 500

if __name__ == '__main__':
    app.run(debug=True)
