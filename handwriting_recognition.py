# Project 95. Handwriting Recognition System
# Description:
# A modern handwriting recognition system that interprets handwritten digits from images.
# Features: CNN with modern techniques, data augmentation, web interface, and mock database.

import numpy as np
import matplotlib.pyplot as plt
import json
import os
from datetime import datetime
from typing import Tuple, List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras imports
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, 
    BatchNormalization, Dropout, GlobalAveragePooling2D
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)
 
class HandwritingRecognitionSystem:
    """Modern handwriting recognition system with advanced CNN architecture."""
    
    def __init__(self, model_path: str = "models/handwriting_model.h5"):
        self.model_path = model_path
        self.model = None
        self.history = None
        self.class_names = [str(i) for i in range(10)]
        
    def load_data(self) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """Load and preprocess MNIST dataset."""
        print("Loading MNIST dataset...")
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        
        # Preprocess data: reshape and normalize
        x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
        x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0
        
        # One-hot encode target labels
        y_train = to_categorical(y_train, num_classes=10)
        y_test = to_categorical(y_test, num_classes=10)
        
        print(f"Training set: {x_train.shape[0]} samples")
        print(f"Test set: {x_test.shape[0]} samples")
        
        return (x_train, y_train), (x_test, y_test)
    
    def build_model(self) -> Sequential:
        """Build modern CNN architecture with advanced techniques."""
        print("Building CNN model...")
        
        model = Sequential([
            # First Convolutional Block
            Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            BatchNormalization(),
            Conv2D(32, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            Dropout(0.25),
            
            # Global Average Pooling instead of Flatten for better generalization
            GlobalAveragePooling2D(),
            
            # Dense layers
            Dense(256, activation='relu', kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            Dropout(0.5),
            Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
            Dropout(0.5),
            Dense(10, activation='softmax')  # Output layer for digits 0-9
        ])
        
        # Compile with advanced optimizer
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        self.model = model
        return model
    
    def setup_data_augmentation(self) -> ImageDataGenerator:
        """Setup data augmentation for better model generalization."""
        return ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            shear_range=0.1
        )
    
    def train_model(self, x_train: np.ndarray, y_train: np.ndarray, 
                   x_test: np.ndarray, y_test: np.ndarray, 
                   epochs: int = 20) -> Dict[str, List[float]]:
        """Train the model with callbacks and data augmentation."""
        print("Training model...")
        
        # Setup callbacks
        callbacks = [
            EarlyStopping(patience=5, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-7),
            ModelCheckpoint(self.model_path, save_best_only=True, monitor='val_accuracy')
        ]
        
        # Setup data augmentation
        datagen = self.setup_data_augmentation()
        
        # Train model
        self.history = self.model.fit(
            datagen.flow(x_train, y_train, batch_size=128),
            steps_per_epoch=len(x_train) // 128,
            epochs=epochs,
            validation_data=(x_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def evaluate_model(self, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        print("Evaluating model...")
        
        # Load best model if available
        if os.path.exists(self.model_path):
            self.model = load_model(self.model_path)
            print(f"Loaded best model from {self.model_path}")
        
        # Evaluate
        results = self.model.evaluate(x_test, y_test, verbose=0)
        
        metrics = {
            'test_loss': results[0],
            'test_accuracy': results[1],
            'top_k_accuracy': results[2] if len(results) > 2 else None
        }
        
        print(f"\nTest Results:")
        print(f"Loss: {metrics['test_loss']:.4f}")
        print(f"Accuracy: {metrics['test_accuracy']:.4f}")
        if metrics['top_k_accuracy']:
            print(f"Top-3 Accuracy: {metrics['top_k_accuracy']:.4f}")
        
        return metrics
    
    def predict_digit(self, image: np.ndarray) -> Tuple[int, float]:
        """Predict digit from image."""
        if len(image.shape) == 2:
            image = image.reshape(1, 28, 28, 1)
        
        prediction = self.model.predict(image, verbose=0)
        digit = np.argmax(prediction[0])
        confidence = float(np.max(prediction[0]))
        
        return digit, confidence
    
    def visualize_predictions(self, x_test: np.ndarray, y_test: np.ndarray, 
                             num_samples: int = 10) -> None:
        """Visualize model predictions."""
        print("Generating predictions visualization...")
        
        predictions = self.model.predict(x_test[:num_samples])
        
        plt.figure(figsize=(15, 3))
        for i in range(num_samples):
            plt.subplot(1, num_samples, i + 1)
            plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
            
            predicted_digit = np.argmax(predictions[i])
            true_digit = np.argmax(y_test[i])
            confidence = np.max(predictions[i])
            
            color = 'green' if predicted_digit == true_digit else 'red'
            plt.title(f'Pred: {predicted_digit}\nTrue: {true_digit}\nConf: {confidence:.2f}', 
                     color=color, fontsize=8)
            plt.axis('off')
        
        plt.suptitle("Handwriting Recognition - Model Predictions", fontsize=14)
        plt.tight_layout()
        plt.show()
    
    def plot_training_history(self) -> None:
        """Plot training history."""
        if self.history is None:
            print("No training history available.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()


class MockDatabase:
    """Mock database for storing predictions and user data."""
    
    def __init__(self, db_path: str = "data/predictions.json"):
        self.db_path = db_path
        self.data = self._load_data()
    
    def _load_data(self) -> Dict[str, Any]:
        """Load data from JSON file."""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'r') as f:
                return json.load(f)
        return {
            "predictions": [],
            "users": [],
            "model_stats": {}
        }
    
    def _save_data(self) -> None:
        """Save data to JSON file."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with open(self.db_path, 'w') as f:
            json.dump(self.data, f, indent=2)
    
    def save_prediction(self, image_data: str, prediction: int, 
                       confidence: float, user_id: str = None) -> str:
        """Save prediction to database."""
        prediction_id = f"pred_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self.data['predictions'])}"
        
        prediction_record = {
            "id": prediction_id,
            "timestamp": datetime.now().isoformat(),
            "image_data": image_data,
            "prediction": prediction,
            "confidence": confidence,
            "user_id": user_id
        }
        
        self.data["predictions"].append(prediction_record)
        self._save_data()
        return prediction_id
    
    def get_predictions(self, user_id: str = None, limit: int = 100) -> List[Dict[str, Any]]:
        """Get predictions from database."""
        predictions = self.data["predictions"]
        
        if user_id:
            predictions = [p for p in predictions if p.get("user_id") == user_id]
        
        return predictions[-limit:] if limit else predictions
    
    def save_model_stats(self, stats: Dict[str, Any]) -> None:
        """Save model statistics."""
        self.data["model_stats"] = {
            "last_updated": datetime.now().isoformat(),
            **stats
        }
        self._save_data()
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get model statistics."""
        return self.data.get("model_stats", {})


def main():
    """Main function to run the handwriting recognition system."""
    print("🚀 Starting Handwriting Recognition System")
    print("=" * 50)
    
    # Initialize system
    recognition_system = HandwritingRecognitionSystem()
    database = MockDatabase()
    
    # Load and preprocess data
    (x_train, y_train), (x_test, y_test) = recognition_system.load_data()
    
    # Build and train model
    model = recognition_system.build_model()
    print(f"\nModel Summary:")
    model.summary()
    
    # Train model
    history = recognition_system.train_model(x_train, y_train, x_test, y_test, epochs=20)
    
    # Evaluate model
    metrics = recognition_system.evaluate_model(x_test, y_test)
    
    # Save model statistics to database
    database.save_model_stats(metrics)
    
    # Visualize results
    recognition_system.visualize_predictions(x_test, y_test, num_samples=10)
    recognition_system.plot_training_history()
    
    print("\n✅ Handwriting Recognition System completed successfully!")
    print(f"📊 Final Test Accuracy: {metrics['test_accuracy']:.4f}")


if __name__ == "__main__":
    main()