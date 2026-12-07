import streamlit as st
import pandas as pd
import joblib
import json
import os

st.set_page_config(page_title='Term Deposit Subscription Prediction', layout='centered')
st.title('🏦 Term Deposit Subscription Prediction')

MODEL_FILE = 'rf_model.pkl'
FEATURE_FILE = 'feature_columns.json'

# Load model
model = joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None
if model:
    st.success('✅ Model loaded successfully')
else:
    st.error('❌ Model file not found')

# Load feature list
feature_cols = json.load(open(FEATURE_FILE)) if os.path.exists(FEATURE_FILE) else None
if not feature_cols:
    st.error('❌ Feature list not found')

# Input section
st.header('Enter Customer Details')
col1, col2 = st.columns(2)

with col1:
    age = st.slider('Age', 18, 95, 40)
    job = st.selectbox('Job', ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired',
                               'self-employed', 'services', 'student', 'technician', 'unemployed'])
    marital = st.selectbox('Marital Status', ['married', 'single', 'divorced'])
    education = st.selectbox('Education', ['primary', 'secondary', 'tertiary'])
    default = st.selectbox('Credit in Default?', ['no', 'yes'])
    balance = st.number_input('Average Yearly Balance (euros)', value=450)
    housing = st.selectbox('Housing Loan?', ['no', 'yes'])
    loan = st.selectbox('Personal Loan?', ['no', 'yes'])

with col2:
    contact = st.selectbox('Contact Type', ['cellular', 'telephone', 'unknown'])
    day = st.slider('Last Contact Day', 1, 31, 15)
    month = st.selectbox('Last Contact Month', ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
                                                 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])
    duration = st.number_input('Last Contact Duration (seconds)', value=180)
    campaign = st.number_input('Contacts in this Campaign', value=2)
    pdays = st.number_input('Days since Last Contact (-1 = never)', value=-1)
    previous = st.number_input('Number of Past Contacts', value=0)
    poutcome = st.selectbox('Previous Campaign Outcome', ['unknown', 'failure', 'other', 'success'])

# Same preprocessing as training: yes/no -> 1/0, dummies, align columns
input_df = pd.DataFrame([{
    'age': age, 'job': job, 'marital': marital, 'education': education,
    'default': default, 'balance': balance, 'housing': housing, 'loan': loan,
    'contact': contact, 'day': day, 'month': month, 'duration': duration,
    'campaign': campaign, 'pdays': pdays, 'previous': previous, 'poutcome': poutcome
}])

st.subheader('Input Preview')
st.dataframe(input_df)

if st.button('🔍 Predict Subscription'):
    if model is None or feature_cols is None:
        st.error('Model or feature list not loaded.')
    else:
        X_pred = input_df.copy()
        for c in ['default', 'housing', 'loan']:
            X_pred[c] = X_pred[c].map({'yes': 1, 'no': 0})

        X_pred = pd.get_dummies(X_pred, columns=['job', 'marital', 'education', 'contact', 'month', 'poutcome'],
                                prefix=['job', 'marital', 'education', 'contact', 'month', 'poutcome'], dtype=int)

        for c in feature_cols:
            if c not in X_pred.columns:
                X_pred[c] = 0
        X_pred = X_pred[feature_cols]

        pred = model.predict(X_pred)[0]
        prob = model.predict_proba(X_pred)[0][1]

        if pred == 1:
            st.success(f'✅ Likely to SUBSCRIBE: YES (Probability: {prob:.2f})')
        else:
            st.error(f'❌ Unlikely to subscribe: NO (Probability: {prob:.2f})')
        st.progress(float(prob))
