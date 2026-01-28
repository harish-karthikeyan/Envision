# import uvicorn
# import os
# import subprocess
# import sys

# def check_dependencies():
#     """Check if required Python packages are installed."""
#     try:
#         import fastapi
#         import joblib
#         import pandas
#         import requests
#         return True
#     except ImportError as e:
#         print(f"Missing dependency: {e}")
#         print("Please install required packages: pip install fastapi uvicorn pandas scikit-learn requests")
#         return False

# def check_model_files():
#     """Check if model files exist."""
#     model_file = 'weather_condition_model.pkl'
#     scaler_file = 'scaler.pkl'
    
#     missing_files = []
#     if not os.path.exists(model_file):
#         missing_files.append(model_file)
#     if not os.path.exists(scaler_file):
#         missing_files.append(scaler_file)
    
#     if missing_files:
#         print(f"Warning: Missing model files: {', '.join(missing_files)}")
#         print("The API will start but predictions will use fallback data.")
    
#     return len(missing_files) == 0

# def main():
#     """Run the FastAPI application."""
#     print("🌤️  Starting Weather Prediction API...")
    
#     if not check_dependencies():
#         sys.exit(1)
    
#     check_model_files()
    
#     print("🚀 Starting FastAPI server...")
#     print("📊 API will be available at http://localhost:8000")
#     print("📱 Make sure your React frontend is running separately!")
#     print("⚠️  Press CTRL+C to stop the server")
    
#     # Start the FastAPI server
#     uvicorn.run("weather_api:app", host="0.0.0.0", port=8000, reload=True)

# if __name__ == "__main__":
#     main()