"""
Configuration file for X-Ray Analysis System
"""
import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model Configuration
MODEL_CONFIG = {
    'input_shape': (224, 224, 3),
    'model_path': os.path.join(BASE_DIR, 'models', 'xray_classifier.h5'),
    'base_model': 'ResNet50',  # Options: ResNet50, VGG16, InceptionV3, DenseNet121
    'num_classes': 3,  # Normal, Pneumonia, COVID-19
    'weights': 'imagenet'
}

# Class labels for X-ray diagnosis
CLASS_LABELS = {
    0: 'Normal',
    1: 'Pneumonia',
    2: 'COVID-19'
}

# Confidence thresholds
CONFIDENCE_THRESHOLD = 0.6

# Image preprocessing configuration
IMAGE_CONFIG = {
    'target_size': (224, 224),
    'color_mode': 'rgb',
    'rescale': 1./255,
    'allowed_extensions': {'png', 'jpg', 'jpeg', 'dcm'}
}

# API Configuration
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': True,
    'max_content_length': 16 * 1024 * 1024,  # 16MB max file size
}

# Upload folder
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Model directory
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Training Configuration
TRAINING_CONFIG = {
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.0001,
    'validation_split': 0.2,
    'early_stopping_patience': 10,
    'reduce_lr_patience': 5,
    'data_augmentation': True
}
