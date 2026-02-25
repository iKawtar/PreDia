# 🏥 PreDia - Diabetes Prediction Application

**PreDia** is a machine learning project developed to estimate the risk of diabetes using clinical and demographic patient data.
The objective is to explore how supervised learning techniques can support early risk assessment through data-driven modeling.

This project was developed as part of an academic AI course, with a strong focus on data preprocessing, model comparison, and evaluation strategy.

---

## ✨ Features 

- **Advanced ML Models**: Multiple classification algorithms including Random Forest, Gradient Boosting, K-Nearest Neighbors, and SVM 
- **Interactive Web Interface**: User-friendly Streamlit dashboard for real-time predictions 
- **Balanced Dataset Handling**: SMOTE and SMOTEENN techniques to handle imbalanced data  
- **Feature Analysis**: Comprehensive exploratory data analysis and feature importance visualization 
- **Model Optimization**: Hyperparameter tuning using GridSearchCV for optimal performance  
- **Model Persistence**: Trained models and scalers saved for reproducible predictions 
- **Detailed Metrics**: Accuracy, recall, precision, ROC-AUC, and confusion matrices

---

## 🤖 Machine Learning Pipeline 

### Data Preprocessing 
1. **Data Cleaning**: Handling missing values and removing duplicates 
2. **Feature Scaling**: StandardScaler normalization for optimal model performance 
3. **Class Balancing**: SMOTE/SMOTEENN to handle imbalanced diabetes distribution 
4. **Train-Test Split**: 80/20 stratified split to preserve class distribution
   
### Model Training & Evaluation 
- **Multiple Models Trained:** 
- Random Forest Classifier 
- Gradient Boosting Classifier 
- K-Nearest Neighbors 
- Support Vector Machine (SVM)
- **Hyperparameter Optimization:** GridSearchCV with cross-validation 
- **Evaluation Metrics:** 
- Accuracy - 
- Recall (prioritizing detection of positive cases) 
- Precision  
- ROC-AUC Score 
- Confusion Matrix

### Model Selection 
The best performing model is automatically selected and saved for production predictions.

---

## 📊 Dataset 

Dataset used : DiaBD

**Features Used:** 
- age : Patient age
- glucose : Blood glucose level 
- bmi : Body Mass Index 
- systolic_bp : Systolic blood pressure 
- diastolic_bp : Diastolic blood pressure 
- pulse_rate : Heart pulse rate 
- family_diabetes : Family history of diabetes 
- hypertensive : Hypertension status 
- family_hypertension : Family history of hypertension  
- cardiovascular_disease : Cardiovascular disease status 
- stroke : Stroke history 
- gender_encoded : Encoded gender

---

## 🛠️ Technologies & Libraries

- **Frontend**: 
  - streamlit==1.31.0 
- **Data Processing**: 
  - pandas==2.1.4 
  - numpy==1.26.3 
- **Machine Learning**: 
  - scikit-learn==1.3.2 
  - imbalanced-learn==0.11.0 
- **Data Visualization**: 
  - matplotlib==3.8.2 
  - seaborn==0.13.1 
- **Model Persistence**: 
  - pickle (built-in) 

### Python Version Requirement
- **Python**: 3.8 - 3.11 (tested on Python 3.10)

---

## 📁 Project Structure

```
code_source/
├── README.md                         
├── app.py                           
├── Untitled20.ipynb                  # Jupyter notebook for analysis & model training
├── DiabetesDataset.csv              
├── DiabetesDataset_clean.csv         # Cleaned dataset
└── results/
    ├── best_model_*.pkl              # Trained ML model
    ├── scaler_*.pkl                 
    └── results_*.json                
```

---

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Setup Instructions

1. **Clone or download the project**
   ```bash
   cd code_source
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**

    ```bash
    pip install -r requirements.txt
    ```
   
   Install required packages with the adequate versions:
   ```bash
   pip install streamlit pandas numpy scikit-learn matplotlib seaborn
   ```

4. **Ensure dataset is in place**
   - `DiabetesDataset_clean.csv` should be in the project root

---

## 💻 Usage

### Running the Application

1. **Start the Streamlit server**
   ```bash
   streamlit run app.py
   ```

2. **Access the web interface**
   - Opens automatically in your default browser
   - Typically at `http://localhost:8501`

### Using the Prediction Tool

1. **Navigate to the "📊 Prédiction" section** from the sidebar
2. **Fill in the patient information form**:
   - Demographics: Age, gender, height, weight
   - Medical vitals: Glucose level, blood pressure (systolic/diastolic), pulse rate
   - Medical history: Check relevant conditions
3. **Click "Prédire le risque" (Predict Risk)** button
4. **Review the results**:
   - Risk probability and classification
   - Feature importance
   - Health recommendations based on the risk level

---

## ⚠️ Important Disclaimers

**Educational Use Only**: This application is designed for educational purposes to demonstrate ML applications in healthcare.



