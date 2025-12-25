"""
Image Preprocessing Module for X-Ray Images
Handles loading, preprocessing, and augmentation
"""
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import IMAGE_CONFIG, TRAINING_CONFIG


class XRayPreprocessor:
    """
    Preprocessor for X-Ray images
    """
    
    def __init__(self, target_size=(224, 224)):
        """
        Initialize preprocessor
        
        Args:
            target_size: Target size for images (height, width)
        """
        self.target_size = target_size
    
    def load_image(self, image_path):
        """
        Load image from file path
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Loaded image as PIL Image
        """
        try:
            image = Image.open(image_path)
            return image
        except Exception as e:
            raise ValueError(f"Error loading image: {str(e)}")
    
    def load_image_from_bytes(self, image_bytes):
        """
        Load image from bytes
        
        Args:
            image_bytes: Image data as bytes
            
        Returns:
            Loaded image as PIL Image
        """
        try:
            image = Image.open(image_bytes)
            return image
        except Exception as e:
            raise ValueError(f"Error loading image from bytes: {str(e)}")
    
    def convert_to_rgb(self, image):
        """
        Convert image to RGB format
        
        Args:
            image: PIL Image
            
        Returns:
            RGB image
        """
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return image
    
    def resize_image(self, image):
        """
        Resize image to target size
        
        Args:
            image: PIL Image
            
        Returns:
            Resized image
        """
        return image.resize(self.target_size, Image.Resampling.LANCZOS)
    
    def normalize_image(self, image_array):
        """
        Normalize image array to [0, 1] range
        
        Args:
            image_array: Numpy array of image
            
        Returns:
            Normalized image array
        """
        return image_array.astype(np.float32) / 255.0
    
    def apply_clahe(self, image_array):
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        for better contrast in X-ray images
        
        Args:
            image_array: Numpy array of image
            
        Returns:
            Enhanced image array
        """
        # Convert to grayscale for CLAHE
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Convert back to RGB
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        
        return enhanced_rgb
    
    def preprocess_for_prediction(self, image_path=None, image_bytes=None, 
                                  apply_enhancement=True):
        """
        Complete preprocessing pipeline for prediction
        
        Args:
            image_path: Path to image file (optional)
            image_bytes: Image bytes (optional)
            apply_enhancement: Whether to apply CLAHE enhancement
            
        Returns:
            Preprocessed image array ready for model input
        """
        # Load image
        if image_path:
            image = self.load_image(image_path)
        elif image_bytes:
            image = self.load_image_from_bytes(image_bytes)
        else:
            raise ValueError("Either image_path or image_bytes must be provided")
        
        # Convert to RGB
        image = self.convert_to_rgb(image)
        
        # Resize
        image = self.resize_image(image)
        
        # Convert to numpy array
        image_array = np.array(image)
        
        # Apply enhancement if requested
        if apply_enhancement:
            image_array = self.apply_clahe(image_array)
        
        # Normalize
        image_array = self.normalize_image(image_array)
        
        return image_array
    
    def create_data_generator(self, augment=True):
        """
        Create data generator for training
        
        Args:
            augment: Whether to apply data augmentation
            
        Returns:
            ImageDataGenerator instance
        """
        if augment and TRAINING_CONFIG['data_augmentation']:
            # Data augmentation for training
            generator = ImageDataGenerator(
                rescale=1./255,
                rotation_range=15,
                width_shift_range=0.1,
                height_shift_range=0.1,
                shear_range=0.1,
                zoom_range=0.1,
                horizontal_flip=True,
                fill_mode='nearest',
                validation_split=TRAINING_CONFIG['validation_split']
            )
        else:
            # No augmentation for validation/testing
            generator = ImageDataGenerator(
                rescale=1./255,
                validation_split=TRAINING_CONFIG['validation_split']
            )
        
        return generator
    
    def prepare_training_data(self, data_directory, batch_size=32):
        """
        Prepare training and validation data generators
        
        Args:
            data_directory: Directory containing training data
                           Expected structure:
                           data_directory/
                               Normal/
                               Pneumonia/
                               COVID-19/
            batch_size: Batch size for training
            
        Returns:
            Tuple of (train_generator, validation_generator)
        """
        # Training data generator with augmentation
        train_datagen = self.create_data_generator(augment=True)
        
        train_generator = train_datagen.flow_from_directory(
            data_directory,
            target_size=self.target_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation data generator without augmentation
        val_datagen = self.create_data_generator(augment=False)
        
        validation_generator = val_datagen.flow_from_directory(
            data_directory,
            target_size=self.target_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        return train_generator, validation_generator


def preprocess_single_image(image_source, target_size=(224, 224), 
                           apply_enhancement=True):
    """
    Convenience function to preprocess a single image
    
    Args:
        image_source: Either file path (str) or bytes
        target_size: Target size for the image
        apply_enhancement: Whether to apply CLAHE enhancement
        
    Returns:
        Preprocessed image array
    """
    preprocessor = XRayPreprocessor(target_size=target_size)
    
    if isinstance(image_source, str):
        return preprocessor.preprocess_for_prediction(
            image_path=image_source,
            apply_enhancement=apply_enhancement
        )
    else:
        return preprocessor.preprocess_for_prediction(
            image_bytes=image_source,
            apply_enhancement=apply_enhancement
        )
