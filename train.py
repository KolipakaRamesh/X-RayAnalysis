"""
Training Script for X-Ray Classification Model
This script demonstrates how to train the model with your own dataset
"""
import os
import argparse
import matplotlib.pyplot as plt
from datetime import datetime

from model import XRayClassifier
from preprocessing import XRayPreprocessor
from config import MODEL_CONFIG, TRAINING_CONFIG, MODEL_DIR


def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training history
    
    Args:
        history: Training history object
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0, 0].set_title('Model Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train Loss')
    axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 1].set_title('Model Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Precision
    axes[1, 0].plot(history.history['precision'], label='Train Precision')
    axes[1, 0].plot(history.history['val_precision'], label='Val Precision')
    axes[1, 0].set_title('Model Precision')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Recall
    axes[1, 1].plot(history.history['recall'], label='Train Recall')
    axes[1, 1].plot(history.history['val_recall'], label='Val Recall')
    axes[1, 1].set_title('Model Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")
    plt.close()


def train_model(data_dir, base_model='ResNet50', epochs=50, 
                batch_size=32, fine_tune=True):
    """
    Train the X-Ray classification model
    
    Args:
        data_dir: Directory containing training data
                 Expected structure:
                 data_dir/
                     Normal/
                         image1.jpg
                         image2.jpg
                     Pneumonia/
                         image1.jpg
                         image2.jpg
                     COVID-19/
                         image1.jpg
                         image2.jpg
        base_model: Base model architecture to use
        epochs: Number of training epochs
        batch_size: Batch size for training
        fine_tune: Whether to fine-tune the base model
    """
    print("=" * 70)
    print("X-Ray Classification Model Training")
    print("=" * 70)
    
    # Validate data directory
    if not os.path.exists(data_dir):
        raise ValueError(f"Data directory not found: {data_dir}")
    
    print(f"\n📁 Data directory: {data_dir}")
    print(f"🏗️  Base model: {base_model}")
    print(f"📊 Epochs: {epochs}")
    print(f"📦 Batch size: {batch_size}")
    print(f"🔧 Fine-tuning: {fine_tune}")
    
    # Initialize preprocessor
    print("\n" + "=" * 70)
    print("Step 1: Preparing Data")
    print("=" * 70)
    
    preprocessor = XRayPreprocessor(
        target_size=MODEL_CONFIG['input_shape'][:2]
    )
    
    # Prepare data generators
    train_generator, val_generator = preprocessor.prepare_training_data(
        data_dir,
        batch_size=batch_size
    )
    
    print(f"✓ Training samples: {train_generator.samples}")
    print(f"✓ Validation samples: {val_generator.samples}")
    print(f"✓ Classes found: {list(train_generator.class_indices.keys())}")
    
    # Initialize model
    print("\n" + "=" * 70)
    print("Step 2: Building Model")
    print("=" * 70)
    
    num_classes = len(train_generator.class_indices)
    classifier = XRayClassifier(
        base_model_name=base_model,
        num_classes=num_classes
    )
    
    # Build model
    classifier.build_model()
    classifier.compile_model(learning_rate=TRAINING_CONFIG['learning_rate'])
    
    print("\n✓ Model architecture:")
    classifier.get_model_summary()
    
    # Phase 1: Train with frozen base model
    print("\n" + "=" * 70)
    print("Step 3: Training Phase 1 (Frozen Base Model)")
    print("=" * 70)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path_phase1 = os.path.join(
        MODEL_DIR, 
        f'xray_model_{base_model}_phase1_{timestamp}.h5'
    )
    
    history_phase1 = classifier.train(
        train_generator,
        val_generator,
        epochs=epochs // 2 if fine_tune else epochs,
        model_path=model_path_phase1
    )
    
    print(f"\n✓ Phase 1 training completed")
    print(f"✓ Model saved to: {model_path_phase1}")
    
    # Phase 2: Fine-tuning (if enabled)
    if fine_tune:
        print("\n" + "=" * 70)
        print("Step 4: Training Phase 2 (Fine-tuning)")
        print("=" * 70)
        
        # Unfreeze layers
        classifier.unfreeze_layers(num_layers=20)
        
        # Recompile with lower learning rate
        classifier.compile_model(learning_rate=TRAINING_CONFIG['learning_rate'] / 10)
        
        model_path_phase2 = os.path.join(
            MODEL_DIR,
            f'xray_model_{base_model}_phase2_{timestamp}.h5'
        )
        
        history_phase2 = classifier.train(
            train_generator,
            val_generator,
            epochs=epochs // 2,
            model_path=model_path_phase2
        )
        
        print(f"\n✓ Phase 2 training completed")
        print(f"✓ Model saved to: {model_path_phase2}")
        
        # Combine histories
        for key in history_phase1.history.keys():
            history_phase1.history[key].extend(history_phase2.history[key])
    
    # Save final model
    final_model_path = MODEL_CONFIG['model_path']
    classifier.save_model(final_model_path)
    
    print("\n" + "=" * 70)
    print("Step 5: Saving Results")
    print("=" * 70)
    
    # Plot training history
    plot_path = os.path.join(MODEL_DIR, f'training_history_{timestamp}.png')
    plot_training_history(history_phase1, save_path=plot_path)
    
    # Print final metrics
    print("\n📊 Final Training Metrics:")
    print(f"  Training Accuracy: {history_phase1.history['accuracy'][-1]:.4f}")
    print(f"  Validation Accuracy: {history_phase1.history['val_accuracy'][-1]:.4f}")
    print(f"  Training Loss: {history_phase1.history['loss'][-1]:.4f}")
    print(f"  Validation Loss: {history_phase1.history['val_loss'][-1]:.4f}")
    
    print("\n" + "=" * 70)
    print("✓ Training Complete!")
    print("=" * 70)
    print(f"Final model saved to: {final_model_path}")
    print(f"Training history plot: {plot_path}")
    print("\nYou can now use this model with the API server.")
    
    return classifier, history_phase1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train X-Ray Classification Model'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        required=True,
        help='Path to training data directory'
    )
    
    parser.add_argument(
        '--base-model',
        type=str,
        default='ResNet50',
        choices=['ResNet50', 'VGG16', 'InceptionV3', 'DenseNet121'],
        help='Base model architecture'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    
    parser.add_argument(
        '--no-fine-tune',
        action='store_true',
        help='Disable fine-tuning (only train top layers)'
    )
    
    args = parser.parse_args()
    
    # Train model
    train_model(
        data_dir=args.data_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        fine_tune=not args.no_fine_tune
    )
