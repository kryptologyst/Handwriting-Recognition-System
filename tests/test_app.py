"""
Unit tests for the Handwriting Recognition System
"""

import unittest
import json
import os
import tempfile
import numpy as np
from unittest.mock import patch, MagicMock

# Import the main classes
from handwriting_recognition import HandwritingRecognitionSystem, MockDatabase


class TestHandwritingRecognitionSystem(unittest.TestCase):
    """Test cases for the HandwritingRecognitionSystem class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.system = HandwritingRecognitionSystem()
    
    def test_initialization(self):
        """Test system initialization."""
        self.assertIsNone(self.system.model)
        self.assertIsNone(self.system.history)
        self.assertEqual(self.system.class_names, [str(i) for i in range(10)])
        self.assertEqual(self.system.model_path, "models/handwriting_model.h5")
    
    def test_load_data(self):
        """Test data loading functionality."""
        with patch('handwriting_recognition.mnist.load_data') as mock_load:
            # Mock MNIST data
            mock_x_train = np.random.randint(0, 255, (1000, 28, 28), dtype=np.uint8)
            mock_y_train = np.random.randint(0, 10, 1000)
            mock_x_test = np.random.randint(0, 255, (200, 28, 28), dtype=np.uint8)
            mock_y_test = np.random.randint(0, 10, 200)
            
            mock_load.return_value = ((mock_x_train, mock_y_train), (mock_x_test, mock_y_test))
            
            (x_train, y_train), (x_test, y_test) = self.system.load_data()
            
            # Check data shapes and types
            self.assertEqual(x_train.shape, (1000, 28, 28, 1))
            self.assertEqual(x_test.shape, (200, 28, 28, 1))
            self.assertEqual(y_train.shape, (1000, 10))
            self.assertEqual(y_test.shape, (200, 10))
            
            # Check normalization
            self.assertTrue(np.all(x_train >= 0) and np.all(x_train <= 1))
            self.assertTrue(np.all(x_test >= 0) and np.all(x_test <= 1))
    
    def test_build_model(self):
        """Test model building."""
        model = self.system.build_model()
        
        self.assertIsNotNone(model)
        self.assertEqual(model.input_shape, (None, 28, 28, 1))
        self.assertEqual(model.output_shape, (None, 10))
        
        # Check that model is stored
        self.assertEqual(self.system.model, model)
    
    def test_predict_digit(self):
        """Test digit prediction."""
        # Build a simple model for testing
        self.system.build_model()
        
        # Create a mock image
        test_image = np.random.random((28, 28))
        
        with patch.object(self.system.model, 'predict') as mock_predict:
            # Mock prediction result
            mock_predict.return_value = np.array([[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9]])
            
            digit, confidence = self.system.predict_digit(test_image)
            
            self.assertEqual(digit, 9)  # Highest probability at index 9
            self.assertAlmostEqual(confidence, 0.9, places=1)
    
    def test_setup_data_augmentation(self):
        """Test data augmentation setup."""
        datagen = self.system.setup_data_augmentation()
        
        self.assertIsNotNone(datagen)
        # Check that augmentation parameters are set
        self.assertEqual(datagen.rotation_range, 10)
        self.assertEqual(datagen.width_shift_range, 0.1)
        self.assertEqual(datagen.height_shift_range, 0.1)


class TestMockDatabase(unittest.TestCase):
    """Test cases for the MockDatabase class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_db.json")
        self.database = MockDatabase(self.db_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        os.rmdir(self.temp_dir)
    
    def test_initialization(self):
        """Test database initialization."""
        self.assertEqual(self.database.db_path, self.db_path)
        self.assertIn("predictions", self.database.data)
        self.assertIn("users", self.database.data)
        self.assertIn("model_stats", self.database.data)
    
    def test_save_prediction(self):
        """Test saving predictions."""
        prediction_id = self.database.save_prediction(
            image_data="test_image_data",
            prediction=5,
            confidence=0.95,
            user_id="test_user"
        )
        
        self.assertIsNotNone(prediction_id)
        self.assertTrue(prediction_id.startswith("pred_"))
        
        # Check that prediction was saved
        predictions = self.database.get_predictions()
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["prediction"], 5)
        self.assertEqual(predictions[0]["confidence"], 0.95)
        self.assertEqual(predictions[0]["user_id"], "test_user")
    
    def test_get_predictions(self):
        """Test retrieving predictions."""
        # Add some test predictions
        for i in range(5):
            self.database.save_prediction(
                image_data=f"image_{i}",
                prediction=i,
                confidence=0.8 + i * 0.02,
                user_id="test_user"
            )
        
        # Test getting all predictions
        predictions = self.database.get_predictions()
        self.assertEqual(len(predictions), 5)
        
        # Test getting limited predictions
        limited_predictions = self.database.get_predictions(limit=3)
        self.assertEqual(len(limited_predictions), 3)
        
        # Test filtering by user
        user_predictions = self.database.get_predictions(user_id="test_user")
        self.assertEqual(len(user_predictions), 5)
    
    def test_save_model_stats(self):
        """Test saving model statistics."""
        stats = {
            "test_accuracy": 0.95,
            "test_loss": 0.1,
            "epochs": 20
        }
        
        self.database.save_model_stats(stats)
        
        saved_stats = self.database.get_model_stats()
        self.assertEqual(saved_stats["test_accuracy"], 0.95)
        self.assertEqual(saved_stats["test_loss"], 0.1)
        self.assertEqual(saved_stats["epochs"], 20)
        self.assertIn("last_updated", saved_stats)


class TestFlaskApp(unittest.TestCase):
    """Test cases for the Flask application."""
    
    def setUp(self):
        """Set up test fixtures."""
        from app import app
        self.app = app
        self.client = app.test_client()
        self.app.config['TESTING'] = True
    
    def test_index_page(self):
        """Test the main page loads correctly."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Handwriting Recognition', response.data)
    
    def test_health_endpoint(self):
        """Test the health check endpoint."""
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        
        data = json.loads(response.data)
        self.assertIn('status', data)
        self.assertEqual(data['status'], 'healthy')
    
    def test_stats_endpoint(self):
        """Test the stats endpoint."""
        response = self.client.get('/stats')
        self.assertEqual(response.status_code, 200)
        
        data = json.loads(response.data)
        self.assertIn('success', data)
        self.assertTrue(data['success'])
    
    def test_predictions_endpoint(self):
        """Test the predictions endpoint."""
        response = self.client.get('/predictions')
        self.assertEqual(response.status_code, 200)
        
        data = json.loads(response.data)
        self.assertIn('success', data)
        self.assertTrue(data['success'])
        self.assertIn('predictions', data)
    
    def test_predict_endpoint_invalid_data(self):
        """Test predict endpoint with invalid data."""
        response = self.client.post('/predict', 
                                  json={'invalid': 'data'},
                                  content_type='application/json')
        self.assertEqual(response.status_code, 400)
        
        data = json.loads(response.data)
        self.assertIn('error', data)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = os.path.join(self.temp_dir, "test_model.h5")
        self.db_path = os.path.join(self.temp_dir, "test_db.json")
        
        self.system = HandwritingRecognitionSystem(self.model_path)
        self.database = MockDatabase(self.db_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_end_to_end_prediction(self):
        """Test complete prediction workflow."""
        # Build model
        model = self.system.build_model()
        
        # Create test image
        test_image = np.random.random((28, 28))
        
        # Mock model prediction
        with patch.object(model, 'predict') as mock_predict:
            mock_predict.return_value = np.array([[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9]])
            
            # Make prediction
            digit, confidence = self.system.predict_digit(test_image)
            
            # Save to database
            prediction_id = self.database.save_prediction(
                image_data="test_image",
                prediction=digit,
                confidence=confidence,
                user_id="test_user"
            )
            
            # Verify
            self.assertEqual(digit, 9)
            self.assertAlmostEqual(confidence, 0.9, places=1)
            self.assertIsNotNone(prediction_id)
            
            # Check database
            predictions = self.database.get_predictions()
            self.assertEqual(len(predictions), 1)
            self.assertEqual(predictions[0]["prediction"], 9)


if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_suite.addTest(unittest.makeSuite(TestHandwritingRecognitionSystem))
    test_suite.addTest(unittest.makeSuite(TestMockDatabase))
    test_suite.addTest(unittest.makeSuite(TestFlaskApp))
    test_suite.addTest(unittest.makeSuite(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    print(f"{'='*50}")
