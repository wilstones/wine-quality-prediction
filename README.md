# 🍷 Wine Quality Prediction with Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)

## 📋 Overview

This project implements multiple machine learning models to predict wine quality based on physicochemical properties. Using a dataset of wine samples with various chemical attributes, we build and compare different classification models to accurately predict whether a wine is of high quality or not.

## 🎯 Project Objectives

- Develop robust machine learning models for wine quality classification
- Compare performance of different algorithms (Logistic Regression, Random Forest, XGBoost, etc.)
- Implement feature engineering and optimization techniques
- Provide interpretable insights into factors affecting wine quality
- Create a reproducible ML pipeline for wine quality assessment

## 🗂️ Dataset

The dataset contains **3,198 wine samples** with the following features:

| Feature | Description | Unit |
|---------|-------------|------|
| Fixed Acidity | Tartaric acid concentration | g/dm³ |
| Volatile Acidity | Acetic acid concentration | g/dm³ |
| Citric Acid | Citric acid concentration | g/dm³ |
| Residual Sugar | Remaining sugar after fermentation | g/dm³ |
| Chlorides | Salt concentration | g/dm³ |
| Free Sulfur Dioxide | Free SO₂ concentration | mg/dm³ |
| Density | Wine density | g/cm³ |
| pH | Acidity level | 0-14 scale |
| Sulphates | Sulfur dioxide concentration | g/dm³ |
| Alcohol | Alcohol percentage | % vol |
| **Quality** | Target variable (0: Lower Quality, 1: Higher Quality) | Binary |

## 🚀 Key Features

- **Custom Logistic Regression Implementation**: Built from scratch with gradient descent optimization
- **Advanced Optimization**: L-BFGS, Newton-Raphson, and regularization techniques
- **Model Comparison**: Multiple algorithms benchmarked for performance
- **Feature Engineering**: Standardization and feature importance analysis
- **Comprehensive Evaluation**: Accuracy, precision, recall, F1-score, and confusion matrices
- **Visualization**: Loss curves, confusion matrices, and feature importance plots

## 📊 Models Implemented

1. **Basic Logistic Regression** (Custom Implementation)
   - Gradient descent optimization
   - Learning rate scheduling
   - Training accuracy: ~73%

2. **Optimized Logistic Regression** 
   - L-BFGS optimization
   - L2 regularization
   - Cross-validation for hyperparameter tuning

3. **Ensemble Methods** (Planned)
   - Random Forest
   - XGBoost
   - Voting Classifier

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/wkmatombo/wine-quality-prediction.git
cd wine-quality-prediction
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 📁 Project Structure

```
wine-quality-prediction/
│
├── README.md                 # Project documentation
├── requirements.txt          # Python dependencies
├── LICENSE                   # MIT license
├── .gitignore               # Git ignore file
│
├── notebooks/
│   └── Predicting_Wine_Quality.ipynb  # Main analysis notebook
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py     # Data cleaning and preparation
│   ├── feature_engineering.py    # Feature creation and selection
│   ├── models.py                 # Model implementations
│   ├── evaluation.py             # Model evaluation utilities
│   └── visualization.py          # Plotting functions
│
├── data/
│   ├── raw/                     # Original data files
│   └── processed/               # Preprocessed data
│
├── models/
│   └── saved_models/            # Trained model files
│
├── results/
│   ├── figures/                 # Generated plots
│   └── metrics/                 # Performance metrics
│
└── tests/
    └── test_models.py           # Unit tests
```

## 🎮 Usage

### Quick Start

1. **Run the Jupyter Notebook**
```bash
jupyter notebook notebooks/Predicting_Wine_Quality.ipynb
```

2. **Run as Python Script**
```bash
python src/train_model.py --model logistic_regression --data data/wine_quality.csv
```

### Python API Example

```python
from src.models import WineQualityPredictor
from src.data_preprocessing import load_and_preprocess_data

# Load and preprocess data
X_train, X_test, y_train, y_test = load_and_preprocess_data('data/wine_quality.csv')

# Initialize and train model
model = WineQualityPredictor(model_type='logistic_regression')
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate
accuracy = model.evaluate(X_test, y_test)
print(f"Model Accuracy: {accuracy:.2%}")
```

## 📈 Results

### Model Performance Comparison

| Model | Training Accuracy | Test Accuracy | F1-Score |
|-------|------------------|---------------|----------|
| Basic Logistic Regression | 73.2% | 72.8% | 0.73 |
| Optimized Logistic Regression | 74.5% | 73.9% | 0.74 |
| Random Forest (Planned) | - | - | - |
| XGBoost (Planned) | - | - | - |

### Key Insights

- **Most Important Features**: Alcohol content, volatile acidity, and sulphates show the strongest correlation with wine quality
- **Class Balance**: Dataset is relatively balanced with 53.47% high-quality wines
- **Model Convergence**: Logistic regression converges within 500 iterations with proper learning rate

## 🧪 Testing

Run unit tests:
```bash
pytest tests/ -v
```

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- UCI Machine Learning Repository for wine quality dataset inspiration
- scikit-learn documentation for ML best practices
- The open-source community for various tools and libraries

## 👤 Author

**Willie Matombo**

- LinkedIn: [willie-matombo](https://www.linkedin.com/in/williematombo)
- GitHub: [@wkmatombo](https://github.com/wkmatombo)
- Email: wkmatombo@gmail.com

## 🚀 Future Enhancements

- [ ] Implement deep learning models (Neural Networks)
- [ ] Add feature for real-time prediction via web API
- [ ] Create interactive dashboard with Streamlit
- [ ] Implement automated hyperparameter tuning
- [ ] Add support for red vs white wine classification
- [ ] Deploy model to cloud (AWS/Azure)
- [ ] Add explainability features (SHAP values)

## 📊 Citation

If you use this project in your research, please cite:

```bibtex
@misc{matombo2024wine,
  author = {Willie Matombo},
  title = {Wine Quality Prediction with Machine Learning},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/wkmatombo/wine-quality-prediction}
}
```

---

⭐ **If you find this project helpful, please consider giving it a star!**
