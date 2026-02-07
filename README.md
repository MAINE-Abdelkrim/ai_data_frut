# Fruit Quality AI - Detection System

An end-to-end AI project for detecting fruit and vegetable quality using deep learning. This educational project demonstrates the complete machine learning workflow from data preparation to deployment.

## 🎯 Features

- **Deep Learning Model**: MobileNetV2-based CNN for efficient quality detection
- **REST API**: FastAPI backend for serving predictions
- **Modern Web Interface**: Beautiful, responsive UI with drag-and-drop upload
- **CLI Testing Tools**: Command-line scripts for quick testing
- **Comprehensive Documentation**: Well-commented code for learning

## 📋 Requirements

- Python 3.8 or higher
- TensorFlow 2.13.0
- FastAPI
- Other dependencies in `requirements.txt`

## 🚀 Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd FruitQualityAI
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Dataset Preparation

Organize your dataset in the following structure:

```
dataset/
├── train/
│   ├── Apple_Healthy/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── Apple_Rotten/
│   ├── Banana_Healthy/
│   ├── Banana_Rotten/
│   └── ...
└── test/ (optional)
    └── ...
```

**Recommended Datasets**:
- [Fruits 360 Dataset](https://www.kaggle.com/datasets/moltean/fruits)
- [Fruit Quality Dataset](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)

## 🎓 Training the Model

Train the model using your dataset:

```bash
python src/training/train_model.py
```

This will:
- Load and preprocess your dataset
- Create a MobileNetV2-based model
- Train for 20 epochs (configurable)
- Save the trained model to `models/fruit_quality_model.h5`
- Generate training history plots

**Training Configuration** (in `src/training/train_model.py`):
- `IMG_SIZE`: Image dimensions (default: 150x150)
- `BATCH_SIZE`: Batch size (default: 32)
- `EPOCHS`: Number of training epochs (default: 20)

## 🧪 Testing the Model

### Method 1: Web Interface (Recommended)

1. **Start the API server**:
   ```bash
   python src/api/api.py
   ```

2. **Open your browser** and navigate to:
   ```
   http://localhost:8000
   ```

3. **Upload an image** using drag-and-drop or file browser

4. **View results** with confidence scores and class probabilities

### Method 2: Command-Line Interface

**Test a single image**:
```bash
python tests/test_single_image.py path/to/image.jpg
```

**Batch test multiple images**:
```bash
python tests/test_batch.py path/to/images/directory
```

### Method 3: Python API

```python
from src.inference.predict import predict_image

# Make a prediction
result = predict_image('path/to/image.jpg', return_all_probabilities=True)

print(f"Predicted: {result['predicted_class']}")
print(f"Confidence: {result['confidence_percent']}")
```

## 🔧 API Documentation

Once the server is running, access the interactive API documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### API Endpoints

- `GET /` - Web interface
- `GET /health` - Health check and model status
- `GET /classes` - List available classes
- `POST /predict` - Upload image and get prediction

## 🧪 Running Unit Tests

Run the test suite:

```bash
pytest tests/test_model.py -v
```

## 📁 Project Structure

```
FruitQualityAI/
├── src/
│   ├── api/
│   │   └── api.py              # FastAPI backend
│   ├── data/
│   │   └── dataloaders.py      # Data loading utilities
│   ├── inference/
│   │   └── predict.py          # Inference module
│   ├── training/
│   │   ├── model_definition.py # Model architecture
│   │   └── train_model.py      # Training script
│   ├── webapp/
│   │   ├── index.html          # Web interface
│   │   ├── styles.css          # Styling
│   │   └── app.js              # Frontend logic
│   └── config.py               # Configuration
├── tests/
│   ├── test_single_image.py    # Single image testing
│   ├── test_batch.py           # Batch testing
│   └── test_model.py           # Unit tests
├── models/                     # Saved models (created after training)
├── dataset/                    # Your dataset (you provide this)
└── requirements.txt            # Python dependencies
```

## 🎨 Web Interface Features

- **Modern Design**: Dark mode with glassmorphism effects
- **Drag & Drop**: Easy image upload
- **Real-time Results**: Instant predictions with confidence scores
- **Responsive**: Works on desktop and mobile devices
- **Visual Feedback**: Animated confidence bars and probability charts

## 🔍 Troubleshooting

### Model Not Found Error
```
ERROR: Model not found at models/fruit_quality_model.h5
```
**Solution**: Train the model first using `python src/training/train_model.py`

### Dataset Not Found Error
```
ERROR: Dataset directory not found
```
**Solution**: Ensure your dataset is in the `dataset/train/` directory with proper structure

### API Connection Error
```
Failed to connect to API
```
**Solution**: Make sure the API server is running (`python src/api/api.py`)

### Low Accuracy
- Ensure you have enough training data (at least 100 images per class)
- Increase training epochs
- Check data quality and labeling
- Consider data augmentation

## 🎯 Next Steps

1. **Improve the model**:
   - Collect more training data
   - Experiment with different architectures
   - Tune hyperparameters

2. **Enhance the interface**:
   - Add batch upload support
   - Display prediction history
   - Add export functionality

3. **Deploy**:
   - Containerize with Docker
   - Deploy to cloud platforms (AWS, GCP, Azure)
   - Add authentication

## 📚 Learning Resources

- [TensorFlow Documentation](https://www.tensorflow.org/tutorials)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)

## 📝 License

This is an educational project. Feel free to use and modify for learning purposes.

## 🤝 Contributing

This is a learning project! Feel free to:
- Report issues
- Suggest improvements
- Add new features
- Improve documentation

---

**Built with ❤️ for AI education**
