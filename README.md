# 🏏 IPL Winner Prediction Project

A **Machine Learning** based project to predict the winner of an IPL match using historical match data such as:
- **Team 1**
- **Team 2**
- **Venue**
- **Season**
- **Run difference** *(optional — for post-match analysis)*

The project includes:
- **Exploratory Data Analysis (EDA)**
- **Feature Engineering**
- **Model Training (Random Forest Classifier)**
- **Interactive Web App (Streamlit)**
- **Command Line Interface (predict.py)**

---


## 📂 Project Structure

IPL Project/
│
├── data/
│ └── IPL_2022_2023.csv # Historical IPL match dataset
│
├── model_artifacts/
│ ├── rf_winner_model.joblib # Trained Random Forest model
│ └── label_encoders.joblib # Label encoders for teams, venues, and winners
│
├── notebooks/
│ ├── eda.py # EDA script
│ └── preprocessing_and_model.ipynb # Data preprocessing + model training
│
├── predict.py # CLI prediction script
├── streamlit_app.py # Streamlit web application
├── requirements.txt # Python dependencies
└── README.md # Project documentation 