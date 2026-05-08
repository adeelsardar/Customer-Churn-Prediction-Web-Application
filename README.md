
%%writefile README.md
# Customer Churn Prediction Web Application

This project provides a full-stack solution for predicting customer churn using machine learning.

## Project Structure
- `app_backend.py`: FastAPI backend that serves the XGBoost model predictions.
- `app_frontend.py`: Streamlit dashboard for user input and data visualization.
- `churn_model.pkl`: Trained XGBoost classifier.
- `Dockerfile`: Containerization script for deployment.
- `requirements.txt`: Python dependencies.

## Features
- **Input Attributes:** Age, Usage (Hrs/Month), Subscription Type, Engagement Score.
- **ML Model:** XGBoost (88% accuracy).
- **Dashboard:** Real-time predictions, confidence scores, and business insights.

## How to Run Locally (Docker)
1. Build the image: `docker build -t churn-app .`
2. Run the container: `docker run -p 8501:8501 -p 8000:8000 churn-app`
3. Access the dashboard at `http://localhost:8501`.
