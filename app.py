from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)

# Load model once at startup
MODEL_PATH = 'brain_tumor_model.h5'
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
IMG_SIZE = 224

model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded successfully")
    else:
        print("⚠️  Model not found. Run the notebook first to train and save the model.")

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Train the model first by running the notebook.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        image_bytes = file.read()
        img_array = preprocess_image(image_bytes)

        predictions = model.predict(img_array)[0]
        predicted_idx = np.argmax(predictions)
        predicted_class = CLASSES[predicted_idx]
        confidence = float(predictions[predicted_idx]) * 100

        result = {
            'prediction': predicted_class,
            'confidence': f'{confidence:.2f}%',
            'probabilities': {
                cls: f'{float(predictions[i])*100:.2f}%'
                for i, cls in enumerate(CLASSES)
            }
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'running',
        'model_loaded': model is not None,
        'classes': CLASSES
    })

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
