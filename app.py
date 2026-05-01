from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load the trained model
def load_model():
    try:
        model_path = os.path.join('models', 'house_price_model.pkl')
        if os.path.exists(model_path):
            model_data = joblib.load(model_path)
            return model_data['models'], model_data['scaler'], model_data['feature_names']
        else:
            return None, None, None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None

# Global variables for models
models, scaler, feature_names = load_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = request.get_json()
        
        # Create feature dictionary
        features = {
            'bedrooms': float(data['bedrooms']),
            'bathrooms': float(data['bathrooms']),
            'sqft_living': float(data['sqft_living']),
            'sqft_lot': float(data['sqft_lot']),
            'floors': float(data['floors']),
            'waterfront': int(data['waterfront']),
            'view': int(data['view']),
            'condition': int(data['condition']),
            'grade': int(data['grade']),
            'sqft_above': float(data['sqft_above']),
            'sqft_basement': float(data['sqft_basement']),
            'yr_built': int(data['yr_built']),
            'yr_renovated': int(data['yr_renovated'])
        }
        
        # Convert to dataframe
        features_df = pd.DataFrame([features])
        
        # Ensure all required features are present
        for feature in feature_names:
            if feature not in features_df.columns:
                features_df[feature] = 0
        
        # Select only the required features in correct order
        features_df = features_df[feature_names]
        
        # Scale the features
        features_scaled = scaler.transform(features_df)
        
        # Get predictions from all models
        predictions = {}
        for name, model in models.items():
            pred = model.predict(features_scaled)[0]
            predictions[name] = float(pred)
        
        # Calculate average prediction
        avg_prediction = np.mean(list(predictions.values()))
        
        # Prepare response
        response = {
            'predictions': predictions,
            'average_prediction': avg_prediction,
            'formatted_predictions': {
                name: f"₹{pred:,.2f}" for name, pred in predictions.items()
            },
            'formatted_average': f"₹{avg_prediction:,.2f}"
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/model_info')
def model_info():
    if models is None:
        return jsonify({'error': 'Model not loaded'}), 400
    
    model_info = {}
    for name, model in models.items():
        model_info[name] = {
            'type': type(model).__name__,
            'parameters': len(model.get_params()) if hasattr(model, 'get_params') else 'N/A'
        }
    
    return jsonify(model_info)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)