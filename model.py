"""
Deep Learning Model for X-Ray Image Classification
Uses Transfer Learning with pre-trained models
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import (
    ResNet50, VGG16, InceptionV3, DenseNet121
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
import numpy as np
from config import MODEL_CONFIG, TRAINING_CONFIG, CLASS_LABELS


class XRayClassifier:
    """
    X-Ray Image Classifier using Transfer Learning
    """
    
    def __init__(self, base_model_name='ResNet50', num_classes=3):
        """
        Initialize the classifier
        
        Args:
            base_model_name: Name of the pre-trained model to use
            num_classes: Number of output classes
        """
        self.base_model_name = base_model_name
        self.num_classes = num_classes
        self.input_shape = MODEL_CONFIG['input_shape']
        self.model = None
        
    def build_model(self, trainable_layers=10):
        """
        Build the transfer learning model
        
        Args:
            trainable_layers: Number of layers to unfreeze for fine-tuning
        """
        # Select base model
        base_models = {
            'ResNet50': ResNet50,
            'VGG16': VGG16,
            'InceptionV3': InceptionV3,
            'DenseNet121': DenseNet121
        }
        
        if self.base_model_name not in base_models:
            raise ValueError(f"Unknown base model: {self.base_model_name}")
        
        # Load pre-trained model without top layers
        base_model = base_models[self.base_model_name](
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        # Build the complete model
        inputs = keras.Input(shape=self.input_shape)
        
        # Preprocessing for the specific model
        x = inputs
        
        # Base model
        x = base_model(x, training=False)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dense layers for classification
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        # Create model
        self.model = keras.Model(inputs, outputs)
        
        print(f"Model built with {self.base_model_name} as base")
        return self.model
    
    def unfreeze_layers(self, num_layers=10):
        """
        Unfreeze the last N layers of the base model for fine-tuning
        
        Args:
            num_layers: Number of layers to unfreeze
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        # Get the base model (first layer after input)
        base_model = self.model.layers[1]
        
        # Unfreeze the last num_layers
        for layer in base_model.layers[-num_layers:]:
            layer.trainable = True
        
        print(f"Unfroze last {num_layers} layers for fine-tuning")
    
    def compile_model(self, learning_rate=0.0001):
        """
        Compile the model with optimizer and loss function
        
        Args:
            learning_rate: Learning rate for the optimizer
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 
                    keras.metrics.Precision(name='precision'),
                    keras.metrics.Recall(name='recall'),
                    keras.metrics.AUC(name='auc')]
        )
        
        print("Model compiled successfully")
    
    def get_callbacks(self, model_path):
        """
        Get training callbacks
        
        Args:
            model_path: Path to save the best model
        """
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=TRAINING_CONFIG['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=TRAINING_CONFIG['reduce_lr_patience'],
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                model_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, train_data, val_data, epochs=50, model_path='model.h5'):
        """
        Train the model
        
        Args:
            train_data: Training data generator
            val_data: Validation data generator
            epochs: Number of epochs
            model_path: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        callbacks = self.get_callbacks(model_path)
        
        history = self.model.fit(
            train_data,
            validation_data=val_data,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def load_model(self, model_path):
        """
        Load a saved model
        
        Args:
            model_path: Path to the saved model
        """
        self.model = keras.models.load_model(model_path)
        print(f"Model loaded from {model_path}")
    
    def save_model(self, model_path):
        """
        Save the model
        
        Args:
            model_path: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        self.model.save(model_path)
        print(f"Model saved to {model_path}")
    
    def predict(self, image):
        """
        Make prediction on a single image
        
        Args:
            image: Preprocessed image array
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() or build_model() first.")
        
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Make prediction
        predictions = self.model.predict(image, verbose=0)
        
        # Get class probabilities
        class_probabilities = predictions[0]
        
        # Get predicted class
        predicted_class = np.argmax(class_probabilities)
        confidence = float(class_probabilities[predicted_class])
        
        # Prepare results
        results = {
            'predicted_class': int(predicted_class),
            'predicted_label': CLASS_LABELS.get(predicted_class, 'Unknown'),
            'confidence': confidence,
            'probabilities': {
                CLASS_LABELS.get(i, f'Class_{i}'): float(prob)
                for i, prob in enumerate(class_probabilities)
            }
        }
        
        return results
    
    def get_model_summary(self):
        """
        Get model summary
        """
        if self.model is None:
            raise ValueError("Model not built yet")
        
        return self.model.summary()


# Utility function to create a simple model for demonstration
def create_demo_model():
    """
    Create a simple demo model for testing (without actual training)
    This is useful for API testing without a trained model
    """
    classifier = XRayClassifier(base_model_name='ResNet50', num_classes=3)
    classifier.build_model()
    classifier.compile_model()
    
    return classifier
