#!/usr/bin/env python3
"""
Demo script for Handwriting Recognition System
Quick demonstration of the system capabilities.
"""

import numpy as np
import matplotlib.pyplot as plt
from handwriting_recognition import HandwritingRecognitionSystem, MockDatabase

def create_sample_digit(digit: int) -> np.ndarray:
    """Create a simple sample digit for demonstration."""
    # Create a 28x28 image with the digit
    image = np.zeros((28, 28))
    
    if digit == 0:
        # Draw a simple 0
        for i in range(5, 23):
            image[5, i] = 1.0
            image[22, i] = 1.0
        for i in range(5, 23):
            image[i, 5] = 1.0
            image[i, 22] = 1.0
    elif digit == 1:
        # Draw a simple 1
        for i in range(5, 23):
            image[i, 14] = 1.0
        image[5, 10:18] = 1.0
    elif digit == 7:
        # Draw a simple 7
        image[5, 5:23] = 1.0
        for i in range(5, 23):
            image[i, 20] = 1.0
    else:
        # Default: draw a simple square
        image[10:18, 10:18] = 1.0
    
    return image

def demo_prediction():
    """Demonstrate the prediction system."""
    print("🎯 Handwriting Recognition Demo")
    print("=" * 40)
    
    # Initialize system
    system = HandwritingRecognitionSystem()
    database = MockDatabase()
    
    # Load data and build model
    print("📊 Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = system.load_data()
    
    print("🏗️ Building CNN model...")
    model = system.build_model()
    
    print("🎓 Training model (quick demo with 3 epochs)...")
    history = system.train_model(x_train, y_train, x_test, y_test, epochs=3)
    
    print("📈 Evaluating model...")
    metrics = system.evaluate_model(x_test, y_test)
    
    # Save model stats
    database.save_model_stats(metrics)
    
    # Demo predictions on sample digits
    print("\n🔮 Making predictions on sample digits...")
    sample_digits = [0, 1, 7]
    
    for digit in sample_digits:
        # Create sample image
        sample_image = create_sample_digit(digit)
        
        # Make prediction
        predicted_digit, confidence = system.predict_digit(sample_image)
        
        # Save to database
        prediction_id = database.save_prediction(
            image_data=f"sample_digit_{digit}",
            prediction=predicted_digit,
            confidence=confidence,
            user_id="demo_user"
        )
        
        print(f"Sample {digit}: Predicted {predicted_digit} (confidence: {confidence:.3f})")
    
    # Show recent predictions
    print("\n📋 Recent predictions from database:")
    recent_predictions = database.get_predictions(limit=5)
    for pred in recent_predictions:
        print(f"  - Digit: {pred['prediction']}, Confidence: {pred['confidence']:.3f}")
    
    # Show model statistics
    print("\n📊 Model Statistics:")
    stats = database.get_model_stats()
    for key, value in stats.items():
        if key != 'last_updated':
            print(f"  - {key}: {value}")
    
    print("\n✅ Demo completed successfully!")
    print(f"🎯 Final Test Accuracy: {metrics['test_accuracy']:.4f}")
    
    return system, database

def demo_visualization():
    """Demonstrate visualization capabilities."""
    print("\n🎨 Visualization Demo")
    print("=" * 30)
    
    # Create sample images
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    sample_digits = [0, 1, 7]
    
    for i, digit in enumerate(sample_digits):
        sample_image = create_sample_digit(digit)
        axes[i].imshow(sample_image, cmap='gray')
        axes[i].set_title(f'Sample Digit: {digit}')
        axes[i].axis('off')
    
    plt.suptitle('Sample Handwritten Digits')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    try:
        # Run the demo
        system, database = demo_prediction()
        
        # Show visualization
        demo_visualization()
        
        print("\n🚀 To run the web interface:")
        print("   python app.py")
        print("   Then open: http://localhost:5000")
        
    except KeyboardInterrupt:
        print("\n⏹️ Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        print("Please check your installation and try again.")
