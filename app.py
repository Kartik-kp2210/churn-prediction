import numpy as np
from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

# Load XGBoost model only
xgb_model = joblib.load('XGBoost_model.sav')

# Function to decode predictions
def decode(pred):
    if pred == 1:
        return 'Customer Exits'
    else:
        return 'Customer Stays'

@app.route('/')
def home():
    maind = {
        'customer': {},
        'prediction': ''
    }
    return render_template('index.html', maind=maind)

@app.route('/predict', methods=['POST'])
def predict():
    # List values received from form
    values = [x for x in request.form.values()]

    # Input array for model
    new_array = np.array(values).reshape(1, -1)

    # Column names for customer display
    cols = [
        'CreditScore', 'Geography', 'Gender', 'Age',
        'Tenure', 'Balance', 'NumOfProducts',
        'HasCrCard', 'IsActiveMember', 'EstimatedSalary'
    ]

    # Build customer dictionary
    custd = dict(zip(cols, values))

    # Convert 1/0 to Yes/No for display
    for val in ['HasCrCard', 'IsActiveMember']:
        custd[val] = 'Yes' if custd[val] == '1' else 'No'

    # Run XGBoost prediction with probability extraction
    pred_class = xgb_model.predict(new_array)[0]
    prediction = decode(pred_class)
    
    probabilities = xgb_model.predict_proba(new_array)[0]
    churn_prob = float(probabilities[1]) * 100
    
    if churn_prob > 70:
        risk_tier = "High Risk"
        tier_class = "risk-high"
    elif churn_prob > 30:
        risk_tier = "Medium Risk"
        tier_class = "risk-medium"
    else:
        risk_tier = "Low Risk"
        tier_class = "risk-low"

    maind = {
        'customer': custd,
        'prediction': prediction,
        'churn_probability': round(churn_prob, 1),
        'risk_tier': risk_tier,
        'tier_class': tier_class
    }

    return render_template('index.html', maind=maind)


if __name__ == "__main__":
    app.run(debug=True)
