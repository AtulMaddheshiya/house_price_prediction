import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import warnings
warnings.filterwarnings('ignore')

class HousePricePredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def load_data(self, file_path):
        """Load the house price dataset"""
        self.data = pd.read_csv(file_path)
        print(f"Dataset loaded with {self.data.shape[0]} rows and {self.data.shape[1]} columns")
        return self.data
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n=== DATA EXPLORATION ===")
        print("First 5 rows:")
        print(self.data.head())
        
        print("\nDataset Info:")
        print(self.data.info())
        
        print("\nStatistical Summary:")
        print(self.data.describe())
        
        print("\nMissing Values:")
        print(self.data.isnull().sum())
        
        # Check for correlations
        print("\nFeature Correlations with Price:")
        correlations = self.data.corr()['price'].sort_values(ascending=False)
        print(correlations)
        
        return correlations
    
    def preprocess_data(self):
        """Preprocess the data for machine learning"""
        print("\n=== DATA PREPROCESSING ===")
        
        # Select features for prediction
        feature_columns = ['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 
                          'floors', 'waterfront', 'view', 'condition', 'grade',
                          'sqft_above', 'sqft_basement', 'yr_built', 'yr_renovated']
        
        self.X = self.data[feature_columns]
        self.y = self.data['price']
        self.feature_names = feature_columns
        
        print(f"Features selected: {len(feature_columns)}")
        print(f"Feature columns: {feature_columns}")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        print(f"Training set size: {self.X_train.shape[0]}")
        print(f"Test set size: {self.X_test.shape[0]}")
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("Data preprocessing completed!")
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def train_models(self):
        """Train multiple machine learning models"""
        print("\n=== MODEL TRAINING ===")
        
        # Linear Regression
        print("Training Linear Regression...")
        lr_model = LinearRegression()
        lr_model.fit(self.X_train_scaled, self.y_train)
        self.models['Linear Regression'] = lr_model
        
        # Random Forest
        print("Training Random Forest...")
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(self.X_train_scaled, self.y_train)
        self.models['Random Forest'] = rf_model
        
        # Gradient Boosting (XGBoost-like)
        print("Training Gradient Boosting...")
        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb_model.fit(self.X_train_scaled, self.y_train)
        self.models['Gradient Boosting'] = gb_model
        
        print("All models trained successfully!")
        return self.models
    
    def evaluate_models(self):
        """Evaluate all trained models"""
        print("\n=== MODEL EVALUATION ===")
        results = {}
        
        for name, model in self.models.items():
            # Predictions
            y_pred_train = model.predict(self.X_train_scaled)
            y_pred_test = model.predict(self.X_test_scaled)
            
            # Metrics
            train_mse = mean_squared_error(self.y_train, y_pred_train)
            test_mse = mean_squared_error(self.y_test, y_pred_test)
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            results[name] = {
                'Train MSE': train_mse,
                'Test MSE': test_mse,
                'Train R²': train_r2,
                'Test R²': test_r2,
                'Test MAE': test_mae
            }
            
            print(f"\n{name}:")
            print(f"  Train R²: {train_r2:.4f}")
            print(f"  Test R²: {test_r2:.4f}")
            print(f"  Test MSE: {test_mse:.2f}")
            print(f"  Test MAE: {test_mae:.2f}")
        
        return results
    
    def get_feature_importance(self):
        """Get feature importance from tree-based models"""
        print("\n=== FEATURE IMPORTANCE ===")
        
        # Only for tree-based models
        tree_models = ['Random Forest', 'Gradient Boosting']
        
        for model_name in tree_models:
            if model_name in self.models:
                model = self.models[model_name]
                importance = model.feature_importances_
                
                # Create feature importance dataframe
                feature_importance = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': importance
                }).sort_values('importance', ascending=False)
                
                print(f"\n{model_name} Feature Importance:")
                print(feature_importance)
                
        return feature_importance
    
    def predict_price(self, features_dict):
        """Predict house price for given features"""
        # Convert dictionary to dataframe
        features_df = pd.DataFrame([features_dict])
        
        # Ensure all required features are present
        for feature in self.feature_names:
            if feature not in features_df.columns:
                features_df[feature] = 0
        
        # Select only the required features in correct order
        features_df = features_df[self.feature_names]
        
        # Scale the features
        features_scaled = self.scaler.transform(features_df)
        
        # Get predictions from all models
        predictions = {}
        for name, model in self.models.items():
            pred = model.predict(features_scaled)[0]
            predictions[name] = pred
            
        return predictions
    
    def save_model(self, filepath='models/house_price_model.pkl'):
        """Save the trained model"""
        model_data = {
            'models': self.models,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='models/house_price_model.pkl'):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        self.models = model_data['models']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        print(f"Model loaded from {filepath}")

def main():
    # Initialize predictor
    predictor = HousePricePredictor()
    
    # Load data
    data = predictor.load_data('data/house_data.csv')
    
    # Explore data
    predictor.explore_data()
    
    # Preprocess data
    predictor.preprocess_data()
    
    # Train models
    predictor.train_models()
    
    # Evaluate models
    results = predictor.evaluate_models()
    
    # Show feature importance
    predictor.get_feature_importance()
    
    # Example prediction
    print("\n=== EXAMPLE PREDICTION ===")
    sample_house = {
        'bedrooms': 3,
        'bathrooms': 2,
        'sqft_living': 2000,
        'sqft_lot': 8000,
        'floors': 2,
        'waterfront': 0,
        'view': 1,
        'condition': 3,
        'grade': 8,
        'sqft_above': 1800,
        'sqft_basement': 200,
        'yr_built': 1990,
        'yr_renovated': 2010
    }
    
    predictions = predictor.predict_price(sample_house)
    print("Sample house features:")
    for key, value in sample_house.items():
        print(f"  {key}: {value}")
    
    print("\nPredicted prices:")
    for model_name, price in predictions.items():
        print(f"  {model_name}: ₹{price:,.2f}")
    
    # Save model
    predictor.save_model()

if __name__ == "__main__":
    main()