import requests
import json

def test_prediction_api():
    """Test the house price prediction API"""
    
    # Test data
    test_data = {
        "bedrooms": 3,
        "bathrooms": 2,
        "sqft_living": 2000,
        "sqft_lot": 8000,
        "floors": 2,
        "waterfront": 0,
        "view": 1,
        "condition": 3,
        "grade": 8,
        "sqft_above": 1800,
        "sqft_basement": 200,
        "yr_built": 1990,
        "yr_renovated": 2010
    }
    
    try:
        # Test prediction endpoint
        response = requests.post('http://127.0.0.1:5000/predict', 
                               json=test_data,
                               headers={'Content-Type': 'application/json'})
        
        if response.status_code == 200:
            result = response.json()
            print("✅ API Test Successful!")
            print(f"Average Predicted Price: {result['formatted_average']}")
            print("\nIndividual Model Predictions:")
            for model, price in result['formatted_predictions'].items():
                print(f"  {model}: {price}")
        else:
            print(f"❌ API Test Failed with status code: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to the server. Make sure the Flask app is running.")
    except Exception as e:
        print(f"❌ Error testing API: {e}")

def test_model_info():
    """Test the model info endpoint"""
    try:
        response = requests.get('http://127.0.0.1:5000/model_info')
        if response.status_code == 200:
            result = response.json()
            print("\n✅ Model Info Retrieved:")
            for model, info in result.items():
                print(f"  {model}: {info['type']}")
        else:
            print(f"❌ Model info request failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Error getting model info: {e}")

if __name__ == "__main__":
    print("Testing House Price Prediction API...")
    print("=" * 50)
    test_prediction_api()
    test_model_info()
    print("=" * 50)
    print("Test completed!")