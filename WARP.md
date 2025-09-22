# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

This is an **Argument Quality Analyzer** - a machine learning web application that evaluates the quality of written arguments on a 1-10 scale. The project uses Ridge regression trained on the Webis ArgQuality20 dataset to predict argument quality across multiple dimensions including relevance, logical quality, rhetorical quality, dialectical quality, and text length.

## Core Architecture

### Data Pipeline
- **Dataset**: Webis ArgQuality20 (`data/webis-argquality20-full.csv`) - academic dataset with human-annotated argument quality scores
- **Features**: Text processed using TF-IDF vectorization with configurable parameters
- **Normalization**: Original scores normalized to 1-10 scale using percentile-based mapping for intuitive interpretation

### Machine Learning Models
The project supports two modeling approaches:
1. **Single-output** (`train.py`): Predicts only "Combined Quality" score
2. **Multi-output** (`train_enhanced.py`): Predicts all quality dimensions simultaneously using `MultiOutputRegressor`

**Model Architecture**:
- Base algorithm: Ridge regression with L2 regularization
- Feature extraction: TF-IDF with 1500-2000 features, unigrams/bigrams, English stop words removed
- Performance target: MAE ~1.35, accuracy 63.8% within ±1.5 points

### Web Applications
The project includes multiple Flask application variants:
- `src/app.py` / `src/app_enhanced.py`: Full-featured web UI with Bootstrap styling, multi-metric analysis
- `src/app_simple.py`: Simplified single-metric version
- `src/app_fixed.py`: Alternative UI with detailed quality meter visualization

**Key Features**:
- Web interface for argument input and quality assessment
- REST API endpoint (`/api/predict`) for programmatic access
- Real-time quality categorization (Excellent, Good, Fair, Poor, Very Poor)
- Responsive Bootstrap UI with gradient styling and progress indicators

## Development Commands

### Environment Setup
```powershell
# Activate virtual environment
.\.venv\Scripts\activate.ps1

# Install dependencies (if requirements file exists)
pip install flask scikit-learn pandas numpy joblib pathlib
```

### Model Training
```powershell
# Train single-output model (Combined Quality only)
python src/train.py

# Train enhanced multi-output model (all quality dimensions)
python src/train_enhanced.py
```

### Running Applications
```powershell
# Enhanced multi-metric analyzer (recommended)
python src/app.py
# or
python src/app_enhanced.py

# Simple single-metric analyzer
python src/app_simple.py

# Alternative UI version
python src/app_fixed.py

# All applications run on http://localhost:5000
```

### Testing and Analysis
```powershell
# Test basic model predictions
python test_improved_model.py

# Test enhanced multi-metric API
python test_enhanced.py

# Analyze model behavior and data distribution
python analyze_model.py
```

### Single Test Execution
To test a specific quality prediction:
```powershell
python -c "
import joblib
from pathlib import Path
import numpy as np
MODEL_DIR = Path('models')
vectorizer = joblib.load(MODEL_DIR / 'tfidf_vectorizer_enhanced.joblib')
model = joblib.load(MODEL_DIR / 'enhanced_quality_model.joblib')
text = 'Your argument text here'
features = vectorizer.transform([text])
predictions = np.clip(model.predict(features)[0], 1, 10)
print(f'Quality scores: {predictions}')
"
```

## Key Implementation Details

### Data Handling
- **Missing data markers**: `-4.0` values in original dataset represent missing/invalid scores and are filtered out
- **Quality dimensions**: Combined Quality, Relevance, Logical Quality, Rhetorical Quality, Dialectical Quality, Text Length
- **Score normalization**: Maps original distribution to intuitive 1-10 scale where 8-10 is "Excellent", 6-8 is "Good", etc.

### Model Persistence
All trained artifacts are saved in `models/` directory:
- `*_enhanced.joblib`: Multi-output model versions (recommended)
- `tfidf_vectorizer*.joblib`: Text feature extractors
- `quality_metrics_metadata.joblib`: Performance metrics and model configuration
- `normalization_params.joblib`: Score transformation parameters

### API Integration
REST endpoint format:
```json
POST /api/predict
Content-Type: application/json
{
  "argument": "Your argument text here"
}

Response:
{
  "scores": {"Combined Quality": 7.2, "Relevance": 6.8, ...},
  "categories": {"Combined Quality": "Good", "Relevance": "Good", ...},
  "overall_performance": {"mae": 1.35, "accuracy_1_5": 63.8}
}
```

### Performance Expectations
- **Training time**: 1-2 minutes on typical hardware
- **Prediction latency**: <100ms per argument
- **Model size**: ~300KB for enhanced model, ~100KB for basic
- **Memory usage**: ~50MB loaded models

The codebase is designed for easy experimentation with different model configurations, UI variations, and quality metrics while maintaining consistent data processing and evaluation approaches.