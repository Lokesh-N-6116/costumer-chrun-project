from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the trained model and scaler
try:
    model = joblib.load('model.joblib')
    scaler = joblib.load('scaler.joblib')
    print("Model and Scaler loaded successfully!")
except Exception as e:
    print(f"Error loading model/scaler: {e}")
    model = None
    scaler = None

# Preprocessing mappings (must match training script exactly)
gender_map = {'Female': 0, 'Male': 1}
sub_map = {'Basic': 0, 'Standard': 1, 'Premium': 2}
contract_map = {'Monthly': 0, 'Quarterly': 1, 'Annual': 2}

# Feature definitions
num_cols = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls', 'Payment Delay', 'Total Spend', 'Last Interaction']
cat_cols = ['Gender', 'Subscription Type', 'Contract Length']
feature_cols = num_cols + cat_cols

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'error': 'Machine learning model is not loaded.'}), 500
        
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided.'}), 400

        # Extract features and validate presence
        errors = []
        extracted_data = {}
        
        # Verify categorical columns and map them
        for col, mapping in [('Gender', gender_map), ('Subscription Type', sub_map), ('Contract Length', contract_map)]:
            val = data.get(col)
            if val is None:
                errors.append(f"Missing required field: {col}")
            elif val not in mapping:
                errors.append(f"Invalid value for {col}. Must be one of: {list(mapping.keys())}")
            else:
                extracted_data[col] = mapping[val]
                
        # Verify numerical columns and cast them
        for col in num_cols:
            val = data.get(col)
            if val is None:
                errors.append(f"Missing required field: {col}")
            else:
                try:
                    extracted_data[col] = float(val)
                except ValueError:
                    errors.append(f"Field {col} must be a number.")
                    
        if errors:
            return jsonify({'error': 'Validation failed', 'details': errors}), 400

        # Construct DataFrame in the exact same feature order as trained
        input_df = pd.DataFrame([extracted_data])[feature_cols]

        # Scale only numeric columns
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        # Get prediction and probabilities
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        # Return results
        return jsonify({
            'status': 'success',
            'churn_prediction': prediction,
            'churn_probability': round(probability * 100, 2),
            'risk_level': 'High' if probability >= 0.5 else 'Low'
        })

    except Exception as e:
        return jsonify({'error': 'An internal error occurred', 'message': str(e)}), 500

if __name__ == '__main__':
    # Run the server on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
