# Handwriting Recognition System

A modern, AI-powered handwriting recognition system that can identify handwritten digits (0-9) using advanced Convolutional Neural Networks (CNN). Features a beautiful web interface, real-time predictions, and comprehensive model management.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![Flask](https://img.shields.io/badge/Flask-2.3+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## Features

### Advanced AI Model
- **Modern CNN Architecture**: Deep convolutional neural network with BatchNormalization, Dropout, and Global Average Pooling
- **Data Augmentation**: Real-time augmentation during training for better generalization
- **Model Persistence**: Automatic model saving and loading with best weights restoration
- **High Accuracy**: Achieves >99% accuracy on MNIST test set

### Interactive Web Interface
- **Canvas Drawing**: Draw digits directly in the browser with mouse or touch support
- **Real-time Predictions**: Instant AI-powered digit recognition
- **Confidence Visualization**: Visual confidence bars and detailed statistics
- **Responsive Design**: Works seamlessly on desktop and mobile devices
- **Modern UI**: Beautiful, intuitive interface with smooth animations

### Data Management
- **Mock Database**: JSON-based storage for predictions and model statistics
- **Prediction History**: Track and view recent predictions
- **Model Statistics**: Monitor model performance and accuracy metrics
- **User Tracking**: Optional user identification for prediction analytics

### Developer Features
- **RESTful API**: Clean API endpoints for integration
- **Error Handling**: Comprehensive error handling and user feedback
- **Health Monitoring**: Built-in health check endpoints
- **Modular Design**: Clean, object-oriented code structure

## Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/handwriting-recognition-system.git
   cd handwriting-recognition-system
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:5000` to access the web interface.

### Alternative: Command Line Usage

For direct model training and evaluation:

```bash
python handwriting_recognition.py
```

## Usage Guide

### Web Interface

1. **Draw a Digit**: Use your mouse or finger to draw a digit (0-9) on the canvas
2. **Get Prediction**: Click the "Predict" button to analyze your handwriting
3. **View Results**: See the predicted digit, confidence score, and visual feedback
4. **Clear Canvas**: Use the "Clear" button to start over

### API Endpoints

#### `POST /predict`
Make a prediction from a drawn image.

**Request Body:**
```json
{
  "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA...",
  "user_id": "optional_user_id"
}
```

**Response:**
```json
{
  "prediction": 7,
  "confidence": 0.9876,
  "prediction_id": "pred_20241201_143022_001",
  "success": true
}
```

#### `GET /predictions`
Get recent predictions.

**Query Parameters:**
- `user_id` (optional): Filter by user
- `limit` (optional): Number of predictions to return (default: 50)

#### `GET /stats`
Get model statistics.

**Response:**
```json
{
  "stats": {
    "test_accuracy": 0.9923,
    "test_loss": 0.0256,
    "last_updated": "2024-12-01T14:30:22"
  },
  "success": true
}
```

#### `GET /health`
Health check endpoint.

## Architecture

### Model Architecture

The CNN model uses a modern architecture with the following layers:

```
Input (28x28x1) 
    ↓
Conv2D(32) + BatchNorm + ReLU
    ↓
Conv2D(32) + BatchNorm + ReLU
    ↓
MaxPooling2D(2x2) + Dropout(0.25)
    ↓
Conv2D(64) + BatchNorm + ReLU
    ↓
Conv2D(64) + BatchNorm + ReLU
    ↓
MaxPooling2D(2x2) + Dropout(0.25)
    ↓
Conv2D(128) + BatchNorm + ReLU
    ↓
Dropout(0.25)
    ↓
GlobalAveragePooling2D()
    ↓
Dense(256) + BatchNorm + ReLU + L2 Regularization
    ↓
Dropout(0.5)
    ↓
Dense(128) + BatchNorm + ReLU + L2 Regularization
    ↓
Dropout(0.5)
    ↓
Dense(10, softmax)  # Output layer
```

### Key Features

- **Batch Normalization**: Stabilizes training and improves convergence
- **Dropout**: Prevents overfitting
- **Global Average Pooling**: Reduces parameters and improves generalization
- **L2 Regularization**: Additional overfitting prevention
- **Data Augmentation**: Rotation, shifting, zooming, and shearing

## 📁 Project Structure

```
handwriting-recognition-system/
├── app.py                          # Flask web application
├── handwriting_recognition.py      # Core ML system
├── requirements.txt                # Python dependencies
├── README.md                      # This file
├── templates/
│   └── index.html                 # Web interface template
├── static/                        # Static assets (CSS, JS, images)
├── models/                        # Saved model files
│   └── handwriting_model.h5      # Trained model
├── data/                          # Data storage
│   └── predictions.json          # Mock database
└── tests/                         # Unit tests
    └── test_app.py               # Test cases
```

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest --cov=. tests/
```

## 🔧 Configuration

### Environment Variables

- `FLASK_ENV`: Set to `development` for debug mode
- `MODEL_PATH`: Path to saved model file
- `DB_PATH`: Path to mock database file

### Model Parameters

Key parameters can be adjusted in `handwriting_recognition.py`:

- `epochs`: Number of training epochs (default: 20)
- `batch_size`: Training batch size (default: 128)
- `learning_rate`: Adam optimizer learning rate (default: 0.001)
- `dropout_rate`: Dropout probability (default: 0.25-0.5)

## Performance

### Model Performance
- **Test Accuracy**: >99% on MNIST test set
- **Training Time**: ~5-10 minutes on modern hardware
- **Inference Speed**: <100ms per prediction
- **Model Size**: ~2MB compressed

### System Requirements
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 500MB for dependencies and data
- **CPU**: Multi-core recommended for training
- **GPU**: Optional but recommended for faster training

## Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

1. Install development dependencies:
   ```bash
   pip install -r requirements.txt
   pip install black flake8 pytest
   ```

2. Format code:
   ```bash
   black .
   ```

3. Lint code:
   ```bash
   flake8 .
   ```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **MNIST Dataset**: The classic handwritten digit dataset
- **TensorFlow/Keras**: The deep learning framework
- **Flask**: The web framework
- **Font Awesome**: Icons used in the interface

## Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/kryptologyst/handwriting-recognition-system/issues) page
2. Create a new issue with detailed information
3. Contact the maintainers

## Future Enhancements

- [ ] Support for handwritten letters (A-Z)
- [ ] Multi-language support
- [ ] Real-time model retraining
- [ ] Advanced visualization tools
- [ ] Mobile app development
- [ ] Cloud deployment options
- [ ] Integration with OCR systems


# Handwriting-Recognition-System
