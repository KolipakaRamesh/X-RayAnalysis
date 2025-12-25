# X-Ray Vision AI 🏥

Advanced medical image analysis system using deep learning for automated X-ray diagnosis. This project utilizes transfer learning with state-of-the-art CNN architectures (ResNet50) to classify chest X-rays.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)
![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)

## 🌟 Features

- **Real-Time Analysis**: Instant auto-analysis upon image upload.
- **Deep Learning Core**: Powered by **ResNet50** (ImageNet pre-trained) with custom classification heads.
- **Model Performance Metrics**: 📊
  - **Certainty Score**: Overall model confidence in the prediction.
  - **Top-2 Gap**: Probability difference between top two diagnoses.
  - **Processing Time**: Analysis speed in milliseconds.
- **Modern Dashboard UI**: 
  - Single-view split interface (No scrolling!).
  - Drag & drop support.
  - Interactive confidence meter and probability visualization.
  - Hidden scrollbars for a clean, premium look.
- **Robust Backend**: Flask REST API serving a live TensorFlow model.
- **CPU Optimized**: Configured to run efficiently on standard hardware using `tensorflow-cpu`.

## 🏗️ Project Structure

```
X-RayAnalysis/
├── app.py                  # Flask REST API server (Main Entry)
├── model.py                # Deep Learning model architecture
├── preprocessing.py        # Image preprocessing pipeline
├── train.py               # Model training script
├── config.py              # Configuration settings
├── requirements.txt       # Dependencies
├── static/                # Single Page App Assets (CSS/JS)
├── templates/             # HTML Templates
├── tests/                 # Automated system tests
├── models/                # Saved models directory
└── uploads/               # Temporary storage for analysis
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
cd X-RayAnalysis

# Create virtual environment
python -m venv venv
# Activate: `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Linux/Mac)

# Install specific dependencies (CPU optimized)
pip install -r requirements.txt
```

### 2. Run the Application

```bash
# On Windows:
.\start.bat

# Or manually:
python app.py
```
The server will initialize the model (building a demo model on first run) and start at `http://localhost:5000`.

### 3. Usage

1. Open **[http://localhost:5000](http://localhost:5000)** in your browser.
2. **Drag & Drop** an X-ray image into the left panel.
3. The AI will **automatically analyze** the image and display results on the right.
4. View detailed **Model Metrics** for technical insights into the diagnosis.

## 📊 Model Training (Optional)

To train the model on your own medical dataset:

1. Organize data: `data/Normal`, `data/Pneumonia`, `data/COVID-19`.
2. Run training:
   ```bash
   python train.py --data-dir path/to/data --epochs 20
   ```
3. The system implements a **two-phase training** strategy (Frozen base feature extraction -> Fine tuning).

## 🧪 Testing

Run system tests to verify functionality:
```bash
python tests/test_system.py
```

## ⚠️ Medical Disclaimer

**for EDUCATIONAL use only.** Not for clinical diagnosis. This tool is a demonstration of AI capabilities in medical imaging and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

## 📄 License
MIT License

