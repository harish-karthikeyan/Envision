import pandas as pd
from sklearn.linear_model import LinearRegression
from datetime import datetime

# Sample training data
data = {
    'temperature': [20, 25, 30, 35, 40],
    'voltage': [18, 20, 22, 24, 26],
    'current': [4.0, 4.5, 5.0, 5.5, 6.0]
}
df = pd.DataFrame(data)

# Train models
voltage_model = LinearRegression()
current_model = LinearRegression()

voltage_model.fit(df[['temperature']], df['voltage'])
current_model.fit(df[['temperature']], df['current'])

# Get user input
temperature = float(input("Enter temperature in Celsius: "))
usage_time = float(input("Enter usage time in hours: "))

# Predict using DataFrame (as required)
input_df = pd.DataFrame([[temperature]], columns=['temperature'])
predicted_voltage = voltage_model.predict(input_df)[0]
predicted_current = current_model.predict(input_df)[0]

# (This is the line you specifically asked for)
# Predict using general model syntax - included for clarity
_ = voltage_model.predict(pd.DataFrame([[temperature]], columns=['temperature']))

# Calculate power, energy, and bill
power = predicted_voltage * predicted_current
energy_used = (power * usage_time) / 1000  # in kWh
rate_per_kwh = 2  # ₹ per unit
bill = energy_used * rate_per_kwh

# Print receipt
print("\n------------------------------")
print("            RECEIPT           ")
print("------------------------------")
print("Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print("Customer: Solar Panel Usage\n")
print(f"Input Temperature: {temperature:.1f} °C")
print(f"Predicted Voltage: {predicted_voltage:.2f} V")
print(f"Predicted Current: {predicted_current:.2f} A")
print(f"Power Consumption: {power:.2f} W")
print(f"Usage Time: {usage_time:.2f} hrs")
print(f"Energy Used: {energy_used:.3f} kWh")
print(f"Rate per Unit: ₹{rate_per_kwh}/kWh")
print("\n------------------------------")
print(f"Total Bill: ₹{bill:.2f}")
print("------------------------------")
print("Thank you for using our service!")
