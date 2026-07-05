import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("US_Accidents_March23.csv",nrows=10000)

# -----------------------------
# Display Dataset
# -----------------------------
print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

print("\nDataset Shape After Cleaning:", df.shape)

# ====================================================
# 1. Accident Severity Distribution
# ====================================================

severity = df["Severity"].value_counts().sort_index()

plt.figure(figsize=(6,5))
plt.bar(severity.index, severity.values)
plt.title("Accident Severity Distribution")
plt.xlabel("Severity")
plt.ylabel("Number of Accidents")
plt.savefig("severity_distribution.png")
plt.show()

# ====================================================
# 2. Top 10 Weather Conditions
# ====================================================

weather = df["Weather_Condition"].value_counts().head(10)

plt.figure(figsize=(10,6))
plt.bar(weather.index, weather.values)
plt.title("Top 10 Weather Conditions")
plt.xlabel("Weather Condition")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("weather_conditions.png")
plt.show()

# ====================================================
# 3. Day vs Night Accidents
# ====================================================

day_night = df["Sunrise_Sunset"].value_counts()

plt.figure(figsize=(5,5))
plt.bar(day_night.index, day_night.values)
plt.title("Day vs Night Accidents")
plt.xlabel("Time of Day")
plt.ylabel("Number of Accidents")
plt.savefig("day_vs_night.png")
plt.show()

# ====================================================
# 4. Accidents Near Traffic Signals
# ====================================================

traffic = df["Traffic_Signal"].value_counts()

plt.figure(figsize=(5,5))
plt.bar(traffic.index.astype(str), traffic.values)
plt.title("Accidents Near Traffic Signals")
plt.xlabel("Traffic Signal")
plt.ylabel("Number of Accidents")
plt.savefig("traffic_signal.png")
plt.show()

# ====================================================
# 5. Top 10 States with Most Accidents
# ====================================================

states = df["State"].value_counts().head(10)

plt.figure(figsize=(10,6))
plt.bar(states.index, states.values)
plt.title("Top 10 States with Most Accidents")
plt.xlabel("State")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("top10_states.png")
plt.show()

# ====================================================
# 6. Temperature Distribution
# ====================================================

plt.figure(figsize=(8,5))
plt.hist(df["Temperature(F)"].dropna(), bins=20)
plt.title("Temperature Distribution During Accidents")
plt.xlabel("Temperature (°F)")
plt.ylabel("Frequency")
plt.savefig("temperature_distribution.png")
plt.show()