"""
Flask Web Application for Handwriting Recognition System
Modern web interface with canvas drawing and real-time predictions.
"""

import os
import base64
import io
import json
from datetime import datetime
from typing import Dict, Any

import numpy as np
from PIL import Image
import cv2
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# Import our handwriting recognition system
from handwriting_recognition import HandwritingRecognitionSystem, MockDatabase

app = Flask(__name__)
app.config['SECRET_KEY'] = 'handwriting_recognition_secret_key_2024'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize the recognition system and database
recognition_system = HandwritingRecognitionSystem()
database = MockDatabase()

# Global variable to store the loaded model
model_loaded = False

def load_model():
    """Load the trained model."""
    global model_loaded
    if not model_loaded:
        try:
            # Try to load existing model
            if os.path.exists(recognition_system.model_path):
                recognition_system.model = recognition_system.model.load_model(recognition_system.model_path)
                print(f"✅ Loaded existing model from {recognition_system.model_path}")
            else:
                # Train a new model if none exists
                print("🔄 No existing model found. Training new model...")
                (x_train, y_train), (x_test, y_test) = recognition_system.load_data()
                recognition_system.build_model()
                recognition_system.train_model(x_train, y_train, x_test, y_test, epochs=5)
                print("✅ Model training completed!")
            
            model_loaded = True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    return True

def preprocess_image(image_data: str) -> np.ndarray:
    """Preprocess image for model prediction."""
    try:
        # Remove data URL prefix if present
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')
        
        # Resize to 28x28 (MNIST size)
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        
        # Convert to numpy array and normalize
        image_array = np.array(image, dtype=np.float32) / 255.0
        
        # Invert colors if needed (white background to black)
        if np.mean(image_array) > 0.5:
            image_array = 1.0 - image_array
        
        # Reshape for model input
        image_array = image_array.reshape(1, 28, 28, 1)
        
        return image_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

@app.route('/')
def index():
    """Main page with drawing canvas."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Predict digit from drawn image."""
    try:
        if not load_model():
            return jsonify({'error': 'Model not available'}), 500
        
        data = request.get_json()
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Preprocess image
        processed_image = preprocess_image(image_data)
        if processed_image is None:
            return jsonify({'error': 'Failed to process image'}), 400
        
        # Make prediction
        digit, confidence = recognition_system.predict_digit(processed_image)
        
        # Save prediction to database
        prediction_id = database.save_prediction(
            image_data=image_data,
            prediction=int(digit),
            confidence=float(confidence),
            user_id=data.get('user_id', 'anonymous')
        )
        
        return jsonify({
            'prediction': int(digit),
            'confidence': float(confidence),
            'prediction_id': prediction_id,
            'success': True
        })
    
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/predictions')
def get_predictions():
    """Get recent predictions."""
    try:
        user_id = request.args.get('user_id')
        limit = int(request.args.get('limit', 50))
        
        predictions = database.get_predictions(user_id=user_id, limit=limit)
        
        return jsonify({
            'predictions': predictions,
            'count': len(predictions),
            'success': True
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats')
def get_stats():
    """Get model statistics."""
    try:
        stats = database.get_model_stats()
        return jsonify({
            'stats': stats,
            'success': True
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'timestamp': datetime.now().isoformat()
    })

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    
    print("🚀 Starting Handwriting Recognition Web App")
    print("=" * 50)
    print("📱 Web interface available at: http://localhost:5000")
    print("🔧 API endpoints:")
    print("   POST /predict - Make predictions")
    print("   GET  /predictions - Get recent predictions")
    print("   GET  /stats - Get model statistics")
    print("   GET  /health - Health check")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
