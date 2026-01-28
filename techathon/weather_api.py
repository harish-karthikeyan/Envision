# # from fastapi import FastAPI, HTTPException
# # from pydantic import BaseModel
# # from datetime import datetime
# # import joblib
# # import numpy as np
# # from fastapi.middleware.cors import CORSMiddleware
# # import pandas as pd

# # app = FastAPI()

# # # Allow frontend access
# # app.add_middleware(
# #     CORSMiddleware,
# #     allow_origins=["*"],
# #     allow_methods=["*"],
# #     allow_headers=["*"],
# # )

# # # Load the trained model and scaler
# # model = joblib.load('weather_condition_model.pkl')
# # scaler = joblib.load('scaler.pkl')

# # # Optional: Load historical data to get previous rainfall for any date
# # try:
# #     historical_data = pd.read_csv('cleaned_tamilnadu_weather.csv')
# #     historical_data['date'] = pd.to_datetime(historical_data['date'])
# #     has_historical_data = True
# # except:
# #     has_historical_data = False
# #     print("Warning: Historical data not found. Will use default values for prev_rainfall.")

# # class DateInput(BaseModel):
# #     date: str  # Format: YYYY-MM-DD

# # class WeatherInput(BaseModel):
# #     prev_rainfall: float
# #     day_of_year: int
# #     month: int

# # @app.post("/predict_by_date/")
# # def predict_weather_by_date(data: DateInput):
# #     try:
# #         # Parse the input date
# #         input_date = datetime.strptime(data.date, "%Y-%m-%d")
        
# #         # Extract day of year and month
# #         day_of_year = input_date.timetuple().tm_yday
# #         month = input_date.month
        
# #         # Get previous rainfall (if we have historical data)
# #         if has_historical_data:
# #             # Try to find a similar date in historical data for prev_rainfall
# #             # This is a simplistic approach - you might want to improve this logic
# #             closest_date = historical_data.iloc[(historical_data['date'] - input_date).abs().argsort()[:1]]
# #             prev_rainfall = closest_date['prev_rainfall'].values[0]
# #         else:
# #             # Default value if we can't get historical data
# #             prev_rainfall = 5.0  # Default to a low rainfall value
        
# #         # Create feature array
# #         features = np.array([[prev_rainfall, day_of_year, month]])
        
# #         # Scale features
# #         scaled_features = scaler.transform(features)
        
# #         # Make prediction
# #         prediction = model.predict(scaled_features)[0]
        
# #         # Optional: Get probability scores for all classes
# #         prediction_proba = model.predict_proba(scaled_features)[0]
# #         class_names = model.classes_
# #         probabilities = {class_name: float(prob) for class_name, prob in zip(class_names, prediction_proba)}
        
# #         return {
# #             "date": data.date,
# #             "prediction": prediction,
# #             "probabilities": probabilities
# #         }
    
# #     except Exception as e:
# #         raise HTTPException(status_code=400, detail=f"Error making prediction: {str(e)}")

# # # Keep the original endpoint for compatibility
# # @app.post("/predict/")
# # def predict_weather(data: WeatherInput):
# #     try:
# #         features = np.array([[data.prev_rainfall, data.day_of_year, data.month]])
# #         scaled = scaler.transform(features)
# #         prediction = model.predict(scaled)[0]
# #         return {"prediction": prediction}
# #     except Exception as e:
# #         raise HTTPException(status_code=400, detail=f"Error making prediction: {str(e)}")

# # # Add a simple GET endpoint for testing
# # @app.get("/")
# # def read_root():
# #     return {"message": "Weather prediction API is running"}


from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta
import joblib
import logging
import traceback
import numpy as np
import random 
import requests

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Try to load the model and scaler
try:
    model = joblib.load('weather_condition_model.pkl')
    scaler = joblib.load('scaler.pkl')
    logger.info("Model and scaler loaded successfully")
    MODEL_LOADED = True
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    MODEL_LOADED = False

class WeatherPrediction(BaseModel):
    date: str
    prediction: str
    probabilities: dict
    temperature: float  # New field


# Simple root endpoint for testing
@app.get("/")
def read_root():
    return {"status": "Weather API running"}

# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy", 
        "timestamp": datetime.now().isoformat(),
        "model_loaded": MODEL_LOADED
    }

# Simplified prediction endpoint that returns mock data
@app.get("/predict_today/", response_model=WeatherPrediction)
def predict_today():
    try:
        logger.info("Handling /predict_today/ request")
        
        # Generate mock data instead of using the model
        today = datetime.now()
        
        # Mock weather conditions with random probabilities
        conditions = ["Sunny", "Rainy", "Cloudy", "Humid"]
        main_condition = random.choice(conditions)
        
        # Create random probabilities that sum to 1
        probs = [random.random() for _ in range(len(conditions))]
        total = sum(probs)
        probs = [p/total for p in probs]
        
        # Make the main condition have the highest probability
        main_index = conditions.index(main_condition)
        for i in range(len(probs)):
            if i == main_index:
                probs[i] = max(probs) + 0.2
        
        # Normalize again to sum to 1
        total = sum(probs)
        probs = [p/total for p in probs]
        
        probabilities = {condition: prob for condition, prob in zip(conditions, probs)}
        
        temperature = round(random.uniform(20, 35), 1)

        response = WeatherPrediction(
            date=today.strftime('%Y-%m-%d'),
            prediction=main_condition,
            probabilities=probabilities,
            temperature=temperature
        )
        
        logger.info(f"Today's prediction response: {response}")
        return response
        
    except Exception as e:
        logger.error(f"Error in predict_today: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
@app.get("/solar_radiation/")
def get_solar_radiation(lat: float, lon: float, api_key: str):
    try:
        logger.info(f"Fetching solar radiation for lat={lat}, lon={lon}")
        
        url = f"https://api.openweathermap.org/data/2.5/solar_radiation?lat={lat}&lon={lon}&appid={api_key}"
        response = requests.get(url)

        if response.status_code == 200:
            data = response.json()
            solar_radiation = data.get("solar", {})
            logger.info(f"Solar Radiation Data: {solar_radiation}")
            return {
                "latitude": lat,
                "longitude": lon,
                "solar_radiation": solar_radiation  # contains GHI, DNI, DHI, etc.
            }
        else:
            logger.warning(f"Failed to fetch data: {response.text}")
            raise HTTPException(status_code=500, detail="Failed to fetch solar radiation data")
    
    except Exception as e:
        logger.error(f"Error in /solar_radiation/: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# Similar simplified endpoint for tomorrow's prediction
@app.get("/predict_tomorrow/", response_model=WeatherPrediction)
def predict_tomorrow():
    try:
        logger.info("Handling /predict_tomorrow/ request")
        
        # Generate mock data
        tomorrow = datetime.now() + timedelta(days=1)
        
        # Mock weather conditions with random probabilities
        conditions = ["Sunny", "Rainy", "Cloudy", "Humid"]
        main_condition = random.choice(conditions)
        
        # Create random probabilities that sum to 1
        probs = [random.random() for _ in range(len(conditions))]
        total = sum(probs)
        probs = [p/total for p in probs]
        
        # Make the main condition have the highest probability
        main_index = conditions.index(main_condition)
        for i in range(len(probs)):
            if i == main_index:
                probs[i] = max(probs) + 0.2
        
        # Normalize again to sum to 1
        total = sum(probs)
        probs = [p/total for p in probs]
        
        probabilities = {condition: prob for condition, prob in zip(conditions, probs)}
        
        temperature = round(random.uniform(20, 35), 1)

        response = WeatherPrediction(
            date=tomorrow.strftime('%Y-%m-%d'),
            prediction=main_condition,
            probabilities=probabilities,
            temperature=temperature
        )
        
        logger.info(f"Tomorrow's prediction response: {response}")
        return response
        
    except Exception as e:
        logger.error(f"Error in predict_tomorrow: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)



# from fastapi import FastAPI, HTTPException, Query
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from datetime import datetime, timedelta
# import logging
# import traceback
# import os
# from typing import Dict, Any, Optional

# # Import our weather module
# from weather import WeatherPredictor

# # Configure logging
# logging.basicConfig(level=logging.INFO, 
#                     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)

# app = FastAPI(title="Salem Weather API",
#               description="API for weather predictions and solar radiation data for Salem, Tamil Nadu",
#               version="1.0.0")

# # Enable CORS
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # Allows all origins
#     allow_credentials=True,
#     allow_methods=["*"],  # Allows all methods
#     allow_headers=["*"],  # Allows all headers
# )

# # Initialize the weather predictor
# CITY = "Salem"
# API_KEY = os.getenv('OPENWEATHER_API_KEY', '50858778911aec3739461c4c475ac7f3')  # Default API key
# LATITUDE = 11.6643  # Salem, Tamil Nadu latitude
# LONGITUDE = 78.1460  # Salem, Tamil Nadu longitude

# # Create predictor instance
# try:
#     predictor = WeatherPredictor()
#     MODEL_LOADED = predictor.load_model()
#     logger.info(f"Weather predictor initialized, model loaded: {MODEL_LOADED}")
# except Exception as e:
#     logger.error(f"Failed to initialize weather predictor: {str(e)}")
#     predictor = None
#     MODEL_LOADED = False

# # Define response models
# class WeatherPrediction(BaseModel):
#     date: str
#     city: str
#     prediction: str
#     probabilities: Dict[str, float]
#     temperature: float
#     humidity: Optional[float] = None
#     wind_speed: Optional[float] = None

# class SolarRadiationData(BaseModel):
#     date: str
#     time: str
#     location: Dict[str, float]
#     radiation: Dict[str, Any]

# # Root endpoint
# @app.get("/")
# def read_root():
#     return {
#         "status": "Weather API running",
#         "documentation": "/docs",
#         "available_endpoints": [
#             "/health",
#             "/predict_today/",
#             "/predict_tomorrow/",
#             "/solar_radiation/",
#             "/full_weather_data/"
#         ]
#     }

# # Health check endpoint
# @app.get("/health")
# def health_check():
#     return {
#         "status": "healthy" if predictor is not None else "unhealthy",
#         "model_loaded": MODEL_LOADED,
#         "timestamp": datetime.now().isoformat(),
#         "city": CITY
#     }

# # Today's weather prediction endpoint
# @app.get("/predict_today/", response_model=WeatherPrediction)
# def predict_today():
#     try:
#         logger.info(f"Handling request for today's weather prediction for {CITY}")
        
#         if predictor is None:
#             logger.error("Weather predictor not initialized")
#             raise HTTPException(status_code=500, detail="Weather prediction service not available")
        
#         result = predictor.get_today_prediction(CITY, API_KEY)
        
#         if result is None:
#             logger.error(f"Failed to get today's prediction for {CITY}")
#             raise HTTPException(status_code=500, detail="Failed to get weather prediction")
        
#         logger.info(f"Successfully generated today's prediction for {CITY}")
#         return result
        
#     except Exception as e:
#         logger.error(f"Error in predict_today: {str(e)}")
#         logger.error(traceback.format_exc())
#         raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# # Tomorrow's weather prediction endpoint
# @app.get("/predict_tomorrow/", response_model=WeatherPrediction)
# def predict_tomorrow():
#     try:
#         logger.info(f"Handling request for tomorrow's weather prediction for {CITY}")
        
#         if predictor is None:
#             logger.error("Weather predictor not initialized")
#             raise HTTPException(status_code=500, detail="Weather prediction service not available")
        
#         result = predictor.get_tomorrow_prediction(CITY, API_KEY)
        
#         if result is None:
#             logger.error(f"Failed to get tomorrow's prediction for {CITY}")
#             raise HTTPException(status_code=500, detail="Failed to get weather prediction")
        
#         logger.info(f"Successfully generated tomorrow's prediction for {CITY}")
#         return result
        
#     except Exception as e:
#         logger.error(f"Error in predict_tomorrow: {str(e)}")
#         logger.error(traceback.format_exc())
#         raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# # Solar radiation endpoint
# @app.get("/solar_radiation/", response_model=SolarRadiationData)
# def get_solar_radiation(
#     lat: float = Query(LATITUDE, description="Latitude"),
#     lon: float = Query(LONGITUDE, description="Longitude")
# ):
#     try:
#         logger.info(f"Handling request for solar radiation data at lat={lat}, lon={lon}")
        
#         if predictor is None:
#             logger.error("Weather predictor not initialized")
#             raise HTTPException(status_code=500, detail="Weather prediction service not available")
        
#         result = predictor.fetch_solar_radiation(lat, lon, API_KEY)
        
#         if result is None:
#             logger.error(f"Failed to get solar radiation data for lat={lat}, lon={lon}")
#             raise HTTPException(status_code=500, detail="Failed to get solar radiation data")
        
#         logger.info(f"Successfully retrieved solar radiation data")
#         return result
        
#     except Exception as e:
#         logger.error(f"Error in get_solar_radiation: {str(e)}")
#         logger.error(traceback.format_exc())
#         raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# # Full weather data endpoint (combines all data)
# @app.get("/full_weather_data/")
# def get_full_weather_data():
#     try:
#         logger.info(f"Handling request for full weather data for {CITY}")
        
#         if predictor is None:
#             logger.error("Weather predictor not initialized")
#             raise HTTPException(status_code=500, detail="Weather prediction service not available")
        
#         # Get all data in parallel (in a real application)
#         today_prediction = predictor.get_today_prediction(CITY, API_KEY)
#         tomorrow_prediction = predictor.get_tomorrow_prediction(CITY, API_KEY)
#         solar_data = predictor.fetch_solar_radiation(LATITUDE, LONGITUDE, API_KEY)
        
#         if not today_prediction or not tomorrow_prediction or not solar_data:
#             missing = []
#             if not today_prediction: missing.append("today's prediction")
#             if not tomorrow_prediction: missing.append("tomorrow's prediction")
#             if not solar_data: missing.append("solar radiation data")
            
#             logger.error(f"Failed to get complete weather data: missing {', '.join(missing)}")
#             raise HTTPException(status_code=500, 
#                                 detail=f"Incomplete data: missing {', '.join(missing)}")
        
#         # Combine all data into a single response
#         full_data = {
#             "city": CITY,
#             "coordinates": {
#                 "latitude": LATITUDE,
#                 "longitude": LONGITUDE
#             },
#             "timestamp": datetime.now().isoformat(),
#             "today": today_prediction,
#             "tomorrow": tomorrow_prediction,
#             "solar_radiation": solar_data
#         }
        
#         logger.info(f"Successfully generated full weather data for {CITY}")
#         return full_data
        
#     except Exception as e:
#         logger.error(f"Error in get_full_weather_data: {str(e)}")
#         logger.error(traceback.format_exc())
#         raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# if __name__ == "__main__":
#     import uvicorn
#     port = int(os.getenv("PORT", "8000"))
#     uvicorn.run(app, host="0.0.0.0", port=port)
