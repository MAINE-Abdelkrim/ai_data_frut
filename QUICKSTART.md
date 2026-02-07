# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Prepare Your Dataset

Create a `dataset` folder with this structure:

```
dataset/
└── train/
    ├── Apple_Healthy/
    ├── Apple_Rotten/
    ├── Banana_Healthy/
    └── Banana_Rotten/
```

**Don't have a dataset?** Download one:
- [Fruits 360](https://www.kaggle.com/datasets/moltean/fruits)
- [Fruit Quality Dataset](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)

### Step 3: Train the Model

```bash
python src/training/train_model.py
```

Wait for training to complete (10-20 minutes depending on your hardware).

---

## 🧪 Testing Your Model

### Option 1: Web Interface (Easiest!)

1. Start the server:
   ```bash
   python src/api/api.py
   ```

2. Open browser: `http://localhost:8000`

3. Drag & drop an image to test!

### Option 2: Command Line

Test a single image:
```bash
python tests/test_single_image.py path/to/image.jpg
```

Test multiple images:
```bash
python tests/test_batch.py path/to/images/folder
```

### Option 3: Python Code

```python
from src.inference.predict import predict_image

result = predict_image('apple.jpg')
print(f"Prediction: {result['predicted_class']}")
print(f"Confidence: {result['confidence_percent']}")
```

---

## 📊 What You'll See

### Training Output
- Progress bars for each epoch
- Training and validation accuracy
- Loss metrics
- Saved model location

### Web Interface
- Beautiful dark-themed UI
- Drag-and-drop upload
- Real-time predictions
- Confidence scores
- All class probabilities

### CLI Output
- Predicted class name
- Confidence percentage
- Visual probability bars
- Batch statistics

---

## ❓ Common Issues

**"Model not found"**
→ Run training first: `python src/training/train_model.py`

**"Dataset not found"**
→ Create `dataset/train/` folder with your images

**"API not responding"**
→ Make sure server is running: `python src/api/api.py`

---

## 🎯 Next Steps

1. ✅ Train your model
2. ✅ Test with web interface
3. ✅ Try CLI testing
4. 📈 Improve accuracy by adding more data
5. 🚀 Deploy to production

**Need help?** Check the full [README.md](README.md) for detailed documentation.
