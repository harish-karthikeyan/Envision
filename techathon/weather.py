# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import accuracy_score, classification_report
# import warnings
# warnings.filterwarnings('ignore')

# # Load dataset
# data = pd.read_csv('cleaned_tamilnadu_weather.csv')

# # Ensure date is in datetime format
# data['date'] = pd.to_datetime(data['date'])

# # Verify required columns
# required_columns = ['value', 'prev_rainfall', 'day_of_year', 'month']
# if not all(col in data.columns for col in required_columns):
#     raise ValueError("Dataset missing required columns: ", required_columns)

# # Define weather condition based on new rainfall thresholds
# def categorize_weather(rainfall):
#     if rainfall <= 10:
#         return 'Sunny'
#     elif 10 < rainfall <= 200:
#         return 'Humid'
#     elif 200 < rainfall <= 2000:
#         return 'Rainy'
#     else:
#         return 'Stormy'

# data['condition'] = data['value'].apply(categorize_weather)

# # Drop rows with NaN values
# data = data.dropna()

# # Define features and target
# features = ['prev_rainfall', 'day_of_year', 'month']
# target = 'condition'

# # Split data into features (X) and target (y)
# X = data[features]
# y = data[target]

# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Scale features
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# # Initialize and train Random Forest Classifier with class weights
# model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
# model.fit(X_train_scaled, y_train)

# # Make predictions on test set
# y_pred = model.predict(X_test_scaled)

# # Evaluate model
# accuracy = accuracy_score(y_test, y_pred)
# print(f"Model Accuracy: {accuracy:.2f}")
# print("\nClassification Report:")
# print(classification_report(y_test, y_pred))

# # Predict tomorrow's weather condition
# latest_data = data.iloc[-1][features].values.reshape(1, -1)
# latest_data_scaled = scaler.transform(latest_data)
# tomorrow_condition = model.predict(latest_data_scaled)[0]
# print(f"Predicted weather condition for tomorrow: {tomorrow_condition}")

# # Save model and scaler
# import joblib
# joblib.dump(model, 'weather_condition_model.pkl')
# joblib.dump(scaler, 'scaler.pkl')



import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import requests

# Load dataset
df = pd.read_csv(r'D:\envision\techathon\cleaned_tamilnadu_weather.csv')  # Example


# Feature & label setup
X = df[['value', 'day_of_year', 'month', 'prev_rainfall']].values
y = df['condition'].values

# Preprocess
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, 'weather_condition_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

# Evaluate
y_pred = model.predict(X_test)
print("✅ Model Accuracy:", accuracy_score(y_test, y_pred))

# Live weather fetch from OpenWeatherMap
def fetch_current_weather(city_name, api_key):
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city_name}&appid={api_key}&units=metric"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        return {
            'value': data['main']['temp'],  # Using temperature as a proxy for 'value'
            'day_of_year': pd.Timestamp.now().day_of_year,
            'month': pd.Timestamp.now().month,
            'prev_rainfall': data.get('rain', {}).get('1h', 0.0)
        }
    else:
        return {"error": f"Failed to fetch data (HTTP {response.status_code})"}

def fetch_tomorrow_weather(city_name, api_key):
    url = f"http://api.openweathermap.org/data/2.5/forecast?q={city_name}&appid={api_key}&units=metric"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        # Get the weather data for tomorrow (the second time slot in the forecast)
        tomorrow_data = data['list'][1]  # Forecast is given in 3-hour intervals
        tomorrow_timestamp = pd.Timestamp.now() + pd.DateOffset(days=1)
        return {
            'value': tomorrow_data['main']['temp'],  # Temperature for tomorrow
            'day_of_year': tomorrow_timestamp.day_of_year,  # Tomorrow's day of year
            'month': tomorrow_timestamp.month,  # Tomorrow's month
            'prev_rainfall': tomorrow_data.get('rain', {}).get('3h', 0.0)  # Rainfall in the last 3 hours
        }
    else:
        return {"error": f"Failed to fetch data (HTTP {response.status_code})"}

# Predict using live data (for today)
def predict_weather_condition(city_name, api_key):
    weather = fetch_current_weather(city_name, api_key)
    if "error" in weather:
        print(weather["error"])
        return
    print("🌦️ Today's Weather Data:", weather)
    input_features = [[
        weather['value'],
        weather['day_of_year'],
        weather['month'],
        weather['prev_rainfall']
    ]]
    model = joblib.load('weather_condition_model.pkl')
    scaler = joblib.load('scaler.pkl')
    input_scaled = scaler.transform(input_features)
    prediction = model.predict(input_scaled)
    print(f"🔮 Predicted Weather Condition Today in {city_name}: {prediction[0]}")

# Predict using live data (for tomorrow)
def predict_tomorrow_weather_condition(city_name, api_key):
    weather = fetch_tomorrow_weather(city_name, api_key)
    if "error" in weather:
        print(weather["error"])
        return
    print("🌦️ Tomorrow's Weather Data:", weather)
    input_features = [[
        weather['value'],
        weather['day_of_year'],
        weather['month'],
        weather['prev_rainfall']
    ]]
    model = joblib.load('weather_condition_model.pkl')
    scaler = joblib.load('scaler.pkl')
    input_scaled = scaler.transform(input_features)
    prediction = model.predict(input_scaled)
    print(f"🔮 Predicted Weather Condition for Tomorrow in {city_name}: {prediction[0]}")

# Run predictions
if __name__ == '__main__':
    API_KEY = '50858778911aec3739461c4c475ac7f3'  # Replace with your actual key
    city = 'Chennai'
    
    # Predict today's weather
    predict_weather_condition(city, API_KEY)
    
    # Predict tomorrow's weather
    predict_tomorrow_weather_condition(city, API_KEY)

# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score
# import joblib
# import requests
# from datetime import datetime, timedelta
# import logging
# import os

# # Configure logging
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)

# class WeatherPredictor:
#     def __init__(self, model_path='weather_condition_model.pkl', scaler_path='scaler.pkl'):
#         """Initialize the weather predictor with model and scaler paths."""
#         self.model_path = model_path
#         self.scaler_path = scaler_path
#         self.model = None
#         self.scaler = None
#         self.load_model()
    
#     def load_model(self):
#         """Load the model and scaler if they exist, or train new ones if necessary."""
#         try:
#             if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
#                 self.model = joblib.load(self.model_path)
#                 self.scaler = joblib.load(self.scaler_path)
#                 logger.info("Model and scaler loaded successfully")
#                 return True
#             else:
#                 logger.warning("Model or scaler not found. Please train the model first.")
#                 return False
#         except Exception as e:
#             logger.error(f"Error loading model: {str(e)}")
#             return False
    
#     def train_model(self, data_path):
#         """Train a new model using the provided dataset."""
#         try:
#             logger.info(f"Training new model with data from {data_path}")
            
#             # Load dataset
#             df = pd.read_csv(data_path)
            
#             # Feature & label setup
#             X = df[['value', 'day_of_year', 'month', 'prev_rainfall']].values
#             y = df['condition'].values
            
#             # Preprocess
#             self.scaler = StandardScaler()
#             X_scaled = self.scaler.fit_transform(X)
            
#             # Train/test split
#             X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
            
#             # Train model
#             self.model = RandomForestClassifier(n_estimators=100, random_state=42)
#             self.model.fit(X_train, y_train)
            
#             # Save model and scaler
#             joblib.dump(self.model, self.model_path)
#             joblib.dump(self.scaler, self.scaler_path)
            
#             # Evaluate
#             y_pred = self.model.predict(X_test)
#             accuracy = accuracy_score(y_test, y_pred)
#             logger.info(f"Model trained successfully with accuracy: {accuracy:.4f}")
            
#             return True
#         except Exception as e:
#             logger.error(f"Error training model: {str(e)}")
#             return False

#     def fetch_weather_data(self, city_name="Salem", api_key=None):
#         """Fetch current weather data for a given city using OpenWeatherMap API."""
#         if api_key is None:
#             api_key = os.getenv('OPENWEATHER_API_KEY', '50858778911aec3739461c4c475ac7f3')
            
#         url = f"http://api.openweathermap.org/data/2.5/weather?q={city_name},in&appid={api_key}&units=metric"
#         logger.info(f"Fetching current weather data for {city_name}")
        
#         try:
#             response = requests.get(url)
#             if response.status_code == 200:
#                 data = response.json()
#                 current_time = datetime.now()
                
#                 weather_data = {
#                     'city': city_name,
#                     'date': current_time.strftime('%Y-%m-%d'),
#                     'time': current_time.strftime('%H:%M:%S'),
#                     'temperature': data['main']['temp'],
#                     'humidity': data['main']['humidity'],
#                     'pressure': data['main']['pressure'],
#                     'description': data['weather'][0]['description'],
#                     'wind_speed': data['wind']['speed'],
#                     'value': data['main']['temp'],  # Using temperature as value for model
#                     'day_of_year': current_time.timetuple().tm_yday,
#                     'month': current_time.month,
#                     'prev_rainfall': data.get('rain', {}).get('1h', 0.0)
#                 }
                
#                 return weather_data
#             else:
#                 logger.error(f"Failed to fetch weather data: {response.status_code} - {response.text}")
#                 return None
#         except Exception as e:
#             logger.error(f"Error fetching weather data: {str(e)}")
#             return None

#     def fetch_forecast_data(self, city_name="Salem", api_key=None, days=1):
#         """Fetch forecast weather data for a given city and number of days ahead."""
#         if api_key is None:
#             api_key = os.getenv('OPENWEATHER_API_KEY', '50858778911aec3739461c4c475ac7f3')
            
#         url = f"http://api.openweathermap.org/data/2.5/forecast?q={city_name},in&appid={api_key}&units=metric"
#         logger.info(f"Fetching forecast data for {city_name} for {days} days ahead")
        
#         try:
#             response = requests.get(url)
#             if response.status_code == 200:
#                 data = response.json()
                
#                 # Calculate target date (e.g., tomorrow)
#                 target_date = datetime.now() + timedelta(days=days)
#                 target_date_str = target_date.strftime('%Y-%m-%d')
                
#                 # Find forecast for target date (looking at noon forecast)
#                 target_hour = 12  # Noon
#                 closest_forecast = None
#                 min_time_diff = float('inf')
                
#                 for forecast in data['list']:
#                     forecast_time = datetime.fromtimestamp(forecast['dt'])
#                     if forecast_time.strftime('%Y-%m-%d') == target_date_str:
#                         time_diff = abs(forecast_time.hour - target_hour)
#                         if time_diff < min_time_diff:
#                             min_time_diff = time_diff
#                             closest_forecast = forecast
                
#                 if closest_forecast:
#                     forecast_time = datetime.fromtimestamp(closest_forecast['dt'])
#                     forecast_data = {
#                         'city': city_name,
#                         'date': forecast_time.strftime('%Y-%m-%d'),
#                         'time': forecast_time.strftime('%H:%M:%S'),
#                         'temperature': closest_forecast['main']['temp'],
#                         'humidity': closest_forecast['main']['humidity'],
#                         'pressure': closest_forecast['main']['pressure'],
#                         'description': closest_forecast['weather'][0]['description'],
#                         'wind_speed': closest_forecast['wind']['speed'],
#                         'value': closest_forecast['main']['temp'],  # Using temperature as value for model
#                         'day_of_year': forecast_time.timetuple().tm_yday,
#                         'month': forecast_time.month,
#                         'prev_rainfall': closest_forecast.get('rain', {}).get('3h', 0.0)
#                     }
                    
#                     return forecast_data
#                 else:
#                     logger.error(f"No forecast found for target date: {target_date_str}")
#                     return None
#             else:
#                 logger.error(f"Failed to fetch forecast data: {response.status_code} - {response.text}")
#                 return None
#         except Exception as e:
#             logger.error(f"Error fetching forecast data: {str(e)}")
#             return None

#     def fetch_solar_radiation(self, lat=11.6643, lon=78.1460, api_key=None):
#         """Fetch solar radiation data for a given location."""
#         if api_key is None:
#             api_key = os.getenv('OPENWEATHER_API_KEY', '50858778911aec3739461c4c475ac7f3')
            
#         url = f"https://api.openweathermap.org/data/2.5/solar_radiation?lat={lat}&lon={lon}&appid={api_key}"
#         logger.info(f"Fetching solar radiation data for lat={lat}, lon={lon}")
        
#         try:
#             response = requests.get(url)
#             if response.status_code == 200:
#                 data = response.json()
#                 current_time = datetime.now()
                
#                 # Extract solar radiation data
#                 solar_data = {
#                     'date': current_time.strftime('%Y-%m-%d'),
#                     'time': current_time.strftime('%H:%M:%S'),
#                     'location': {
#                         'latitude': lat,
#                         'longitude': lon
#                     }
#                 }
                
#                 # Add solar radiation values if available
#                 if 'solar' in data:
#                     solar_data['radiation'] = data['solar']
#                 else:
#                     # If the API doesn't return solar data (sometimes happens with the free tier),
#                     # provide estimated values based on weather conditions and time of day
#                     weather_data = self.fetch_weather_data("Salem", api_key)
#                     if weather_data:
#                         hour = current_time.hour
#                         is_daytime = 6 <= hour <= 18
                        
#                         cloud_factor = 1.0
#                         if 'clouds' in weather_data:
#                             cloud_factor = 1.0 - (weather_data['clouds'] / 100) * 0.7
                        
#                         # Base radiation values (GHI = global horizontal irradiance)
#                         if is_daytime:
#                             base_ghi = 600 * cloud_factor  # W/m²
#                         else:
#                             base_ghi = 0
                            
#                         solar_data['radiation'] = {
#                             'GHI': base_ghi,  # Global Horizontal Irradiance
#                             'DNI': base_ghi * 0.8,  # Direct Normal Irradiance (estimate)
#                             'DHI': base_ghi * 0.2,  # Diffuse Horizontal Irradiance (estimate)
#                             'estimated': True
#                         }
                
#                 return solar_data
#             else:
#                 logger.error(f"Failed to fetch solar radiation data: {response.status_code} - {response.text}")
#                 return None
#         except Exception as e:
#             logger.error(f"Error fetching solar radiation data: {str(e)}")
#             return None

#     def predict_weather_condition(self, input_data):
#         """Predict weather condition based on input features."""
#         if not self.model or not self.scaler:
#             logger.error("Model or scaler not loaded. Cannot make prediction.")
#             return None
            
#         try:
#             input_features = [[
#                 input_data['value'],
#                 input_data['day_of_year'],
#                 input_data['month'],
#                 input_data['prev_rainfall']
#             ]]
            
#             input_scaled = self.scaler.transform(input_features)
#             prediction = self.model.predict(input_scaled)
#             probabilities = self.model.predict_proba(input_scaled)[0]
            
#             classes = self.model.classes_
#             prob_dict = {cls: float(prob) for cls, prob in zip(classes, probabilities)}
            
#             return {
#                 'prediction': prediction[0],
#                 'probabilities': prob_dict
#             }
#         except Exception as e:
#             logger.error(f"Error making prediction: {str(e)}")
#             return None

#     def get_today_prediction(self, city="Salem", api_key=None):
#         """Get today's weather prediction for the specified city."""
#         weather_data = self.fetch_weather_data(city, api_key)
#         if not weather_data:
#             return None
            
#         prediction = self.predict_weather_condition(weather_data)
#         if not prediction:
#             # Fallback to using the description from the API
#             prediction = {
#                 'prediction': weather_data['description'],
#                 'probabilities': {weather_data['description']: 1.0}
#             }
        
#         # Combine all data
#         result = {
#             'date': weather_data['date'],
#             'city': weather_data['city'],
#             'temperature': weather_data['temperature'],
#             'humidity': weather_data['humidity'],
#             'wind_speed': weather_data['wind_speed'],
#             'prediction': prediction['prediction'],
#             'probabilities': prediction['probabilities']
#         }
        
#         return result
        
#     def get_tomorrow_prediction(self, city="Salem", api_key=None):
#         """Get tomorrow's weather prediction for the specified city."""
#         weather_data = self.fetch_forecast_data(city, api_key, days=1)
#         if not weather_data:
#             return None
            
#         prediction = self.predict_weather_condition(weather_data)
#         if not prediction:
#             # Fallback to using the description from the API
#             prediction = {
#                 'prediction': weather_data['description'],
#                 'probabilities': {weather_data['description']: 1.0}
#             }
        
#         # Combine all data
#         result = {
#             'date': weather_data['date'],
#             'city': weather_data['city'],
#             'temperature': weather_data['temperature'],
#             'humidity': weather_data['humidity'],
#             'wind_speed': weather_data['wind_speed'],
#             'prediction': prediction['prediction'],
#             'probabilities': prediction['probabilities']
#         }
        
#         return result

# if __name__ == '__main__':
#     # Example usage
#     predictor = WeatherPredictor()
    
#     # If model doesn't exist, you can train it
#     # predictor.train_model('cleaned_tamilnadu_weather.csv')
    
#     # Get today's weather prediction
#     today_prediction = predictor.get_today_prediction("Salem")
#     if today_prediction:
#         print(f"Today's weather prediction for Salem: {today_prediction['prediction']}")
#         print(f"Temperature: {today_prediction['temperature']}°C")
    
#     # Get tomorrow's weather prediction
#     tomorrow_prediction = predictor.get_tomorrow_prediction("Salem")
#     if tomorrow_prediction:
#         print(f"Tomorrow's weather prediction for Salem: {tomorrow_prediction['prediction']}")
#         print(f"Temperature: {tomorrow_prediction['temperature']}°C")
    
#     # Get solar radiation data
#     solar_data = predictor.fetch_solar_radiation()
#     if solar_data and 'radiation' in solar_data:
#         print(f"Solar radiation (GHI): {solar_data['radiation'].get('GHI', 'N/A')} W/m²")