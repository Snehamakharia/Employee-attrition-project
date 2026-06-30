# 🎯 Employee Attrition Predictive Analytics Hub

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58.0-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-orange.svg)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Supported-blue.svg)](https://www.docker.com/)

An interactive, premium analytics dashboard built with Python and Streamlit to predict, identify, and analyze employee retention risks. It uses a **Random Forest Classifier** to calculate exact attrition probabilities for individual profiles or batch CSV uploads.

---

## ✨ Features

- **🎯 Single Employee Profiling**:
  - Live prediction with sliders and selector inputs.
  - Generates exact **Attrition Risk %** alongside binary warnings.
  - Dynamic risk factor breakdown alerting managers of issues (e.g., Burnout, career stagnation, low satisfaction).
- **📊 Batch Processing Center**:
  - Drag-and-drop CSV uploader.
  - Automatically validates file columns to ensure accuracy.
  - High-performance predictions with live metrics (total headcount, risk count, retention count, risk rate %).
  - Renders visual, interactive distributions (risk distribution pie charts and risk rates by department).
  - One-click export for prediction reports.
- **💡 Model Insights**:
  - Dynamically extracts and visualizes scikit-learn **Feature Importance** values to show top attrition drivers.
  - Transparent performance reports.
- **🐳 Docker Support**:
  - Pre-configured Dockerfile for immediate deployment.

---

## 🛠️ Tech Stack

- **Frontend / Dashboard**: [Streamlit](https://streamlit.io/) (with modern dark theme settings)
- **Machine Learning Core**: [Scikit-Learn](https://scikit-learn.org/) (Random Forest Classifier)
- **Feature Engineering**: [Category Encoders](https://contrib.scikit-learn.org/category_encoders/) (One-Hot Encoder)
- **Data Engineering**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Data Visualization**: [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)
- **Serialization**: [Joblib](https://joblib.readthedocs.io/)
- **Containerization**: [Docker](https://www.docker.com/)

---

## 📂 Project Structure

```
employee-attrition-project/
├── .gitignore
├── .streamlit/
│   └── config.toml           # Theme and styling parameters
├── Dockerfile                 # Docker configuration
├── README.md                  # Comprehensive Documentation
├── app.py                     # Main Streamlit Application
├── retrain.py                 # Utility script to train and save models
├── test_prediction.py         # Automated pipeline testing script
├── requirements.txt           # Version-locked dependencies
├── models/                    # Serialized Machine Learning models
│   ├── clean_ohe.pkl          # One-Hot Encoder mapping file
│   └── emp_rf.pkl             # Trained Random Forest Classifier
├── data/                      # Historical datasets
│   ├── employee_who_left.csv
│   ├── existing_employee.csv
│   ├── test_file.csv
│   └── case_study-1.xlsx
└── assets/                    # Image assets
    ├── employee_attrition.png
    └── sample.png
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.12+
- Pip package manager

### Local Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Snehamakharia/Employee-attrition-project.git
   cd Employee-attrition-project
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Pipeline Verification Tests**:
   Before running the app, verify that models and packages load correctly in your environment:
   ```bash
   python test_prediction.py
   ```

4. **Launch the Dashboard**:
   ```bash
   streamlit run app.py
   ```
   Open your browser to `http://localhost:8501`.

---

## 🐳 Docker Deployment

To build and run the application in a sandboxed Docker container:

1. **Build the Docker Image**:
   ```bash
   docker build -t employee-attrition-app .
   ```

2. **Run the Container**:
   ```bash
   docker run -p 8501:8501 employee-attrition-app
   ```
   Access the dashboard at `http://localhost:8501`.

---

## 📈 Future Enhancements

1. **Feature Additions**: Integrate predictive models directly with active HR platforms (like Workday, BambooHR) using REST APIs.
2. **Model Upgrades**: Evaluate booster models (like XGBoost, LightGBM) to compare accuracy metrics.
3. **Advanced Analytics**: Add a time-series forecasting model to project organizational turnover rates for the next quarters.
