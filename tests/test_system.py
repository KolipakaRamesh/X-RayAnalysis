"""
Unit tests for the X-Ray Analysis System
"""
import unittest
import numpy as np
from PIL import Image
import io
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import XRayClassifier
from preprocessing import XRayPreprocessor, preprocess_single_image
from config import MODEL_CONFIG, CLASS_LABELS


class TestXRayPreprocessor(unittest.TestCase):
    """Test image preprocessing functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.preprocessor = XRayPreprocessor(target_size=(224, 224))
        
        # Create a test image
        self.test_image = Image.new('RGB', (512, 512), color='white')
        
    def test_resize_image(self):
        """Test image resizing"""
        resized = self.preprocessor.resize_image(self.test_image)
        self.assertEqual(resized.size, (224, 224))
    
    def test_convert_to_rgb(self):
        """Test RGB conversion"""
        grayscale = Image.new('L', (100, 100))
        rgb = self.preprocessor.convert_to_rgb(grayscale)
        self.assertEqual(rgb.mode, 'RGB')
    
    def test_normalize_image(self):
        """Test image normalization"""
        image_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        normalized = self.preprocessor.normalize_image(image_array)
        
        self.assertTrue(normalized.min() >= 0)
        self.assertTrue(normalized.max() <= 1)
        self.assertEqual(normalized.dtype, np.float32)
    
    def test_preprocess_pipeline(self):
        """Test complete preprocessing pipeline"""
        # Save test image to bytes
        img_bytes = io.BytesIO()
        self.test_image.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        # Preprocess
        result = self.preprocessor.preprocess_for_prediction(
            image_bytes=img_bytes,
            apply_enhancement=False
        )
        
        # Check output shape and range
        self.assertEqual(result.shape, (224, 224, 3))
        self.assertTrue(result.min() >= 0)
        self.assertTrue(result.max() <= 1)


class TestXRayClassifier(unittest.TestCase):
    """Test model functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.classifier = XRayClassifier(
            base_model_name='ResNet50',
            num_classes=3
        )
    
    def test_build_model(self):
        """Test model building"""
        model = self.classifier.build_model()
        
        # Check model exists
        self.assertIsNotNone(model)
        
        # Check input shape
        self.assertEqual(
            model.input_shape,
            (None, 224, 224, 3)
        )
        
        # Check output shape
        self.assertEqual(
            model.output_shape,
            (None, 3)
        )
    
    def test_compile_model(self):
        """Test model compilation"""
        self.classifier.build_model()
        self.classifier.compile_model()
        
        # Check optimizer exists
        self.assertIsNotNone(self.classifier.model.optimizer)
    
    def test_prediction_shape(self):
        """Test prediction output shape"""
        self.classifier.build_model()
        self.classifier.compile_model()
        
        # Create dummy input
        dummy_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
        
        # Make prediction
        results = self.classifier.predict(dummy_input)
        
        # Check results structure
        self.assertIn('predicted_class', results)
        self.assertIn('predicted_label', results)
        self.assertIn('confidence', results)
        self.assertIn('probabilities', results)
        
        # Check value ranges
        self.assertGreaterEqual(results['predicted_class'], 0)
        self.assertLess(results['predicted_class'], 3)
        self.assertGreaterEqual(results['confidence'], 0)
        self.assertLessEqual(results['confidence'], 1)
        
        # Check probabilities sum to 1
        prob_sum = sum(results['probabilities'].values())
        self.assertAlmostEqual(prob_sum, 1.0, places=5)


class TestConfig(unittest.TestCase):
    """Test configuration"""
    
    def test_class_labels(self):
        """Test class labels configuration"""
        self.assertEqual(len(CLASS_LABELS), 3)
        self.assertIn(0, CLASS_LABELS)
        self.assertIn(1, CLASS_LABELS)
        self.assertIn(2, CLASS_LABELS)
    
    def test_model_config(self):
        """Test model configuration"""
        self.assertEqual(MODEL_CONFIG['num_classes'], 3)
        self.assertEqual(len(MODEL_CONFIG['input_shape']), 3)
        self.assertIn(MODEL_CONFIG['base_model'], 
                     ['ResNet50', 'VGG16', 'InceptionV3', 'DenseNet121'])


def run_tests():
    """Run all tests"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add tests
    suite.addTests(loader.loadTestsFromTestCase(TestXRayPreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestXRayClassifier))
    suite.addTests(loader.loadTestsFromTestCase(TestConfig))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
