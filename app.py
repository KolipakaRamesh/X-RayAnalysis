"""
Flask REST API for X-Ray Image Analysis
Provides endpoints for image upload and diagnosis prediction
"""
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import io
import traceback
from datetime import datetime

from model import XRayClassifier
from preprocessing import preprocess_single_image
from config import (
    API_CONFIG, UPLOAD_FOLDER, MODEL_CONFIG, 
    CLASS_LABELS, CONFIDENCE_THRESHOLD, IMAGE_CONFIG
)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configure app
app.config['MAX_CONTENT_LENGTH'] = API_CONFIG['max_content_length']
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global model instance
model = None


def initialize_model():
    """
    Initialize or load the model
    """
    global model
    
    try:
        model = XRayClassifier(
            base_model_name=MODEL_CONFIG['base_model'],
            num_classes=MODEL_CONFIG['num_classes']
        )
        
        # Try to load existing model
        if os.path.exists(MODEL_CONFIG['model_path']):
            model.load_model(MODEL_CONFIG['model_path'])
            print(f"✓ Model loaded from {MODEL_CONFIG['model_path']}")
        else:
            # Build a demo model for testing
            print("⚠ No trained model found. Building demo model...")
            model.build_model()
            model.compile_model()
            print("✓ Demo model initialized (predictions will be random)")
            print(f"  To use a trained model, place it at: {MODEL_CONFIG['model_path']}")
        
        return True
    except Exception as e:
        print(f"✗ Error initializing model: {str(e)}")
        traceback.print_exc()
        return False


def allowed_file(filename):
    """
    Check if file extension is allowed
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in IMAGE_CONFIG['allowed_extensions']


@app.route('/')
def index():
    """
    Serve the main page
    """
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    """
    Health check endpoint
    """
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint
    Accepts image file and returns diagnosis
    """
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'error': 'Model not initialized',
                'success': False
            }), 500
        
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({
                'error': 'No file provided',
                'success': False
            }), 400
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({
                'error': 'No file selected',
                'success': False
            }), 400
        
        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({
                'error': f'Invalid file type. Allowed: {IMAGE_CONFIG["allowed_extensions"]}',
                'success': False
            }), 400
        
        # Read image bytes
        image_bytes = io.BytesIO(file.read())
        
        # Track processing time
        import time
        start_time = time.time()
        
        # Preprocess image
        preprocessed_image = preprocess_single_image(
            image_bytes,
            target_size=IMAGE_CONFIG['target_size'],
            apply_enhancement=True
        )
        
        # Make prediction
        results = model.predict(preprocessed_image)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Add confidence assessment
        results['is_confident'] = results['confidence'] >= CONFIDENCE_THRESHOLD
        results['confidence_threshold'] = CONFIDENCE_THRESHOLD
        
        # Add recommendation based on confidence
        if results['is_confident']:
            results['recommendation'] = f"Diagnosis: {results['predicted_label']}"
        else:
            results['recommendation'] = "Low confidence. Please consult a medical professional for accurate diagnosis."
        
        # Calculate additional metrics
        import numpy as np
        probabilities_array = np.array(list(results['probabilities'].values()))
        
        # Entropy (measure of uncertainty)
        entropy = -np.sum(probabilities_array * np.log(probabilities_array + 1e-10))
        max_entropy = -np.log(1.0 / len(probabilities_array))
        normalized_entropy = entropy / max_entropy
        
        # Top-2 probability gap (difference between top 2 predictions)
        sorted_probs = np.sort(probabilities_array)[::-1]
        top2_gap = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else 1.0
        
        # Model metrics
        results['metrics'] = {
            'processing_time_ms': round(processing_time * 1000, 2),
            'entropy': round(float(entropy), 4),
            'normalized_entropy': round(float(normalized_entropy), 4),
            'certainty_score': round((1 - normalized_entropy) * 100, 1),
            'top2_gap': round(top2_gap * 100, 1),
            'model_architecture': MODEL_CONFIG['base_model'],
            'input_resolution': f"{IMAGE_CONFIG['target_size'][0]}x{IMAGE_CONFIG['target_size'][1]}",
            'num_classes': MODEL_CONFIG['num_classes']
        }

        
        # Save uploaded file (optional)
        if request.form.get('save_file', 'false').lower() == 'true':
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_filename = f"{timestamp}_{filename}"
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], save_filename)
            
            # Reset file pointer and save
            file.seek(0)
            file.save(save_path)
            results['saved_path'] = save_path
        
        results['success'] = True
        results['timestamp'] = datetime.now().isoformat()
        
        return jsonify(results), 200
        
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"Error in prediction: {error_trace}")
        
        return jsonify({
            'error': str(e),
            'success': False,
            'timestamp': datetime.now().isoformat()
        }), 500


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """
    Get information about the loaded model
    """
    try:
        if model is None:
            return jsonify({
                'error': 'Model not initialized',
                'success': False
            }), 500
        
        info = {
            'base_model': MODEL_CONFIG['base_model'],
            'input_shape': MODEL_CONFIG['input_shape'],
            'num_classes': MODEL_CONFIG['num_classes'],
            'class_labels': CLASS_LABELS,
            'confidence_threshold': CONFIDENCE_THRESHOLD,
            'model_path': MODEL_CONFIG['model_path'],
            'model_exists': os.path.exists(MODEL_CONFIG['model_path']),
            'success': True
        }
        
        return jsonify(info), 200
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'success': False
        }), 500


@app.route('/api/classes', methods=['GET'])
def get_classes():
    """
    Get available diagnosis classes
    """
    return jsonify({
        'classes': CLASS_LABELS,
        'num_classes': len(CLASS_LABELS),
        'success': True
    }), 200


@app.errorhandler(413)
def request_entity_too_large(error):
    """
    Handle file too large error
    """
    return jsonify({
        'error': 'File too large',
        'max_size_mb': API_CONFIG['max_content_length'] / (1024 * 1024),
        'success': False
    }), 413


if __name__ == '__main__':
    print("=" * 60)
    print("X-Ray Analysis API Server")
    print("=" * 60)
    
    # Initialize model
    if initialize_model():
        print("\n✓ Server ready to start")
        print(f"  API will be available at: http://{API_CONFIG['host']}:{API_CONFIG['port']}")
        print(f"  Supported classes: {list(CLASS_LABELS.values())}")
        print("\n" + "=" * 60)
        
        # Start server
        app.run(
            host=API_CONFIG['host'],
            port=API_CONFIG['port'],
            debug=API_CONFIG['debug']
        )
    else:
        print("\n✗ Failed to initialize model. Server not started.")
