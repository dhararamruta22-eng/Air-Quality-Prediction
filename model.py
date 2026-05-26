import pandas as pd 
#import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings("ignore")


df = pd.read_csv('data/Air_Quality.csv')

df = df.drop(columns=['Unnamed: 15', 'Unnamed: 16'], errors='ignore')

print("Columns in the dataset:")
print(df.columns)

plt.figure(figsize=(10,6))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title('Missing Values Before cleaning')
#plt.show()

plt.savefig("missing_values.png")
plt.close()

#df_before_cleaning = df.copy()
df=df.dropna()
#df=df.drop(columns=['03'], errors='ignore')

plt.figure(figsize=(10,6))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title('Missing Values Aefore cleaning')
#plt.show()

#print("Columns after cleaning:", df.columns)

#target_column = 'Air Quality'

features = [
    'CO(GT)',
    'NO2(GT)', 
    'T', 
    'RH', 
    'AH' 
]

target = 'PT08.S5(O3)'
X = df[features]
y = df[target]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae= mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"R2 score: {r2}")
print(f"Mean Absolute Error : {mae}")
print(f"Mean Squared Error : {mse}")

plt.figure(figsize=(10,6))

plt.plot(y_test[:50], label='Actual AQI')

plt.plot(y_pred[:50], label='Predicted AQI')

plt.legend()

plt.title("Actual vs Predicted AQI")

#plt.show()


# =========================
# SAVE MODEL
# =========================

joblib.dump(model, "air_quality_model.pkl")

joblib.dump(scaler, "scaler.pkl")

print("\nModel Saved Successfully")