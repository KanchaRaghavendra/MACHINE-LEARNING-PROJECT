# Gradient Boosting vs XGBoost: Learning Residual Errors on Telco Customer Churn

A comprehensive machine learning tutorial that demonstrates how **Boosting** algorithms work in practice by comparing two powerful ensemble methods on the Telco Customer Churn dataset.

## 📋 Overview

This project provides an educational exploration of boosting algorithms, specifically:
- **Gradient Boosting Classifier** (from scikit-learn)
- **XGBoost Classifier** (from XGBoost)

The notebook demonstrates how boosting algorithms:
- Learn from residual errors step-by-step
- Improve performance as more trees are added
- Produce feature importance that helps understand churn drivers

**Goal**: To teach the concept of **boosting as residual learning**, not just to achieve high accuracy.

## 🎯 Key Features

- **Data Preprocessing**: Handles missing values, categorical encoding, and data cleaning
- **Model Comparison**: Side-by-side evaluation of Gradient Boosting and XGBoost
- **Comprehensive Evaluation**: Multiple metrics including accuracy, F1-score, ROC-AUC, and confusion matrices
- **Visualization**: 
  - Learning curves showing residual error reduction
  - Feature importance plots
  - ROC curves
  - Confusion matrices
- **Educational Focus**: Explains the underlying mechanics of boosting algorithms

## 📊 Dataset

**Telco Customer Churn Dataset**
- **Source**: [MLBookCamp GitHub Repository](https://github.com/alexeygrigorev/mlbookcamp-code)
- **Size**: 7,032 customers (after cleaning)
- **Features**: 20 features including demographics, services, and billing information
- **Target**: Binary classification (Churn: Yes/No)
- **Class Distribution**: 
  - No Churn: 73.42%
  - Churn: 26.58%

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- Jupyter Notebook or JupyterLab
- pip or conda package manager

### Installation

1. **Clone the repository** (or download the files):
   ```bash
   git clone <repository-url>
   cd <repository-name>
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   
   Or using conda:
   ```bash
   conda install --file requirements.txt
   ```

3. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

4. **Open the notebook**:
   - Open `Coding part.ipynb` in Jupyter

## 📦 Dependencies

The project requires the following Python packages:

- `numpy` - Numerical computing
- `pandas` - Data manipulation and analysis
- `matplotlib` - Plotting and visualization
- `seaborn` - Statistical data visualization
- `scikit-learn` - Machine learning library
- `xgboost` - Extreme Gradient Boosting library

See `requirements.txt` for specific versions.

## 📖 Usage

1. **Run the notebook cells sequentially**:
   - The notebook is designed to be run from top to bottom
   - Each cell builds upon the previous ones

2. **Key Sections**:
   - **Data Loading & Exploration**: Loads the dataset and performs initial analysis
   - **Data Preprocessing**: Cleans data, handles missing values, and encodes categorical variables
   - **Model Training**: Trains both Gradient Boosting and XGBoost classifiers
   - **Model Evaluation**: Compares performance metrics and visualizations
   - **Feature Importance**: Analyzes which features drive churn predictions

3. **Expected Results**:
   - **Gradient Boosting**: 
     - Test Accuracy: ~79.60%
     - Test F1-Score: ~0.58
     - Test ROC-AUC: ~0.84
   - **XGBoost**:
     - Test Accuracy: ~79.25%
     - Test F1-Score: ~0.57
     - Test ROC-AUC: ~0.84

## 🔬 Model Configuration

### Gradient Boosting Classifier
```python
GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)
```

### XGBoost Classifier
```python
XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)
```

## 📈 Results & Insights

### Performance Comparison

Both models achieve similar performance on the test set:
- **Accuracy**: ~79-80%
- **ROC-AUC**: ~0.84
- **F1-Score**: ~0.57-0.58

### Key Findings

1. **Learning Curves**: Both models show decreasing log-loss as more trees are added, demonstrating the residual learning process
2. **Feature Importance**: Top features include:
   - Contract type
   - Tenure
   - Total charges
   - Payment method
3. **Model Similarity**: Both models show similar performance, with slight variations in feature importance rankings

## 📁 Project Structure

```
.
├── Coding part.ipynb          # Main Jupyter notebook
├── README.md                   # This file
├── requirements.txt            # Python dependencies
└── .gitignore                  # Git ignore file
```

## 🛠️ Technical Details

### Data Preprocessing Steps

1. **Missing Value Handling**: 
   - Converted `TotalCharges` to numeric (handled spaces)
   - Dropped rows with missing `TotalCharges`

2. **Feature Engineering**:
   - Removed `customerID` (identifier, not a feature)
   - One-hot encoded categorical variables
   - Converted target variable to binary (Yes → 1, No → 0)

3. **Train-Test Split**:
   - 80% training, 20% testing
   - Stratified split to preserve class distribution

### Evaluation Metrics

- **Accuracy**: Overall correctness
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the ROC curve
- **Confusion Matrix**: Detailed classification breakdown
- **Log-Loss**: Probabilistic error metric

## 🎓 Educational Value

This project is designed to help learners understand:

1. **How Boosting Works**: Step-by-step residual error learning
2. **Model Comparison**: Practical differences between scikit-learn and XGBoost implementations
3. **Evaluation Metrics**: When and how to use different performance measures
4. **Feature Importance**: Interpreting model decisions
5. **Learning Curves**: Understanding model convergence

## 🤝 Contributing

This is an educational project. Suggestions and improvements are welcome!

## 📝 License

This project is for educational purposes. The dataset is publicly available and used for learning purposes.

## 👤 Author

**Raghavendra K**  
Student ID: 24089775

## 🙏 Acknowledgments

- Dataset source: [MLBookCamp](https://github.com/alexeygrigorev/mlbookcamp-code)
- Scikit-learn and XGBoost development teams
- University of Hull - Machine Learning & Neural Networks Course

## 📚 References

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Gradient Boosting Explained](https://en.wikipedia.org/wiki/Gradient_boosting)

---

**Note**: This project is part of the Machine Learning & Neural Networks course assignment (Individual Assignment - 40%).

