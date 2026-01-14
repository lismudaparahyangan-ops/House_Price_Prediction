"""
House Price Prediction Model Training
Features: Area, Bedrooms, Bathrooms, Year Built, Location Score
Target: Price in USD
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# Create realistic sample dataset
np.random.seed(42)
n_samples = 1000

data = {
    'area_sqft': np.random.randint(800, 5000, n_samples),
    'bedrooms': np.random.randint(1, 6, n_samples),
    'bathrooms': np.random.randint(1, 4, n_samples),
    'year_built': np.random.randint(1960, 2023, n_samples),
    'location_score': np.random.uniform(3.0, 9.5, n_samples),  # 1-10 score
    'has_garage': np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
    'has_garden': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
}

# Create price with realistic formula
base_price = (
    data['area_sqft'] * 150 + 
    data['bedrooms'] * 20000 + 
    data['bathrooms'] * 15000 +
    (data['year_built'] - 1960) * 500 +
    data['location_score'] * 30000 +
    data['has_garage'] * 25000 +
    data['has_garden'] * 15000
)

# Add some randomness
price = base_price + np.random.normal(0, 50000, n_samples)
data['price'] = np.maximum(price, 100000)  # Minimum price $100,000

df = pd.DataFrame(data)
print("Dataset Sample:")
print(df.head())
print(f"\nDataset Shape: {df.shape}")

# Save sample data
df.to_csv('data/sample_house_data.csv', index=False)

# Prepare features and target
X = df.drop('price', axis=1)
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n" + "="*50)
print("MODEL EVALUATION")
print("="*50)
print(f"Mean Absolute Error: ${mae:,.2f}")
print(f"R² Score: {r2:.4f}")
print(f"Average Price: ${y.mean():,.2f}")
print(f"MAE as % of Avg Price: {(mae/y.mean()*100):.2f}%")

# Save model and scaler
joblib.dump(model, 'house_price_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\nModel saved as 'house_price_model.pkl'")
print("Scaler saved as 'scaler.pkl'")

# Test prediction with sample input
sample_house = [[
    2000,  # area_sqft
    3,     # bedrooms
    2,     # bathrooms
    2010,  # year_built
    7.5,   # location_score
    1,     # has_garage
    1      # has_garden
]]

sample_scaled = scaler.transform(sample_house)
predicted_price = model.predict(sample_scaled)[0]
print(f"\nSample Prediction:")
print(f"For a 2000 sqft, 3BR, 2BA house built in 2010")
print(f"with location score 7.5/10, garage and garden:")
print(f"Predicted Price: ${predicted_price:,.2f}")