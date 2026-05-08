import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")

st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("Predict the likelihood of a customer leaving the service based on usage and engagement.")

# Sidebar for inputs
st.sidebar.header("Customer Attributes")
age = st.sidebar.slider("Age", 18, 100, 35)
usage = st.sidebar.slider("Usage (Hours/Month)", 0, 200, 50)
engagement = st.sidebar.slider("Engagement Score", 0, 100, 70)
subscription = st.sidebar.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])

# Predict button
if st.sidebar.button("Predict Churn"):
    # In a real deployment, this URL would point to your running FastAPI service
    # For this demo, we represent the logic or a local call
    input_data = {
        "age": age,
        "usage_hrs_pc": usage,
        "subscription_type": subscription,
        "engagement_score": engagement
    }
    
    try:
        # Placeholder for API logic or direct model call for the UI demo
        # In production: response = requests.post("http://backend:8000/predict", json=input_data)
        # For display, we'll simulate the response format:
        import joblib
        model = joblib.load('churn_model.pkl')
        features = joblib.load('model_features.pkl')
        
        df_input = pd.DataFrame([input_data])
        df_input = pd.get_dummies(df_input)
        for col in features:
            if col not in df_input.columns: df_input[col] = 0
        df_input = df_input[features]
        
        prob = model.predict_proba(df_input)[0][1]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Churn Probability", f"{prob:.2%}")
            if prob > 0.5:
                st.error("⚠️ High Risk of Churn")
            else:
                st.success("✅ Low Risk of Churn")
                
        with col2:
            st.subheader("Business Insights")
            if prob > 0.5:
                st.write("- Offer a loyalty discount.")
                st.write("- Schedule a check-in call.")
            else:
                st.write("- Upsell Premium features.")
                st.write("- Encourage social sharing.")
                
    except Exception as e:
        st.error(f"Error connecting to backend: {e}")
else:
    st.info("Adjust values in the sidebar and click Predict.")

print("Frontend script 'app_frontend.py' created.")
