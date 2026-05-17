from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


# ============================================================
# LOAD DATA DAN TRAIN MODEL
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "Car_sales.xlsx"

df = pd.read_excel(DATA_PATH)

df_clean = df.copy()

df_clean["Latest_Launch"] = pd.to_datetime(
    df_clean["Latest_Launch"],
    errors="coerce"
)

numeric_cols = df_clean.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = df_clean.select_dtypes(include=["object"]).columns

for col in numeric_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

for col in categorical_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

if df_clean["Latest_Launch"].isnull().sum() > 0:
    df_clean["Latest_Launch"] = df_clean["Latest_Launch"].fillna(
        df_clean["Latest_Launch"].median()
    )

selected_features = [
    "Vehicle_type",
    "Engine_size",
    "Horsepower",
    "Wheelbase",
    "Width",
    "Length",
    "Curb_weight",
    "Fuel_capacity",
    "Fuel_efficiency",
    "Power_perf_factor"
]

target = "Price_in_thousands"

model_data = df_clean[selected_features + [target]]

X = model_data[selected_features]
y = model_data[target]

X = pd.get_dummies(
    X,
    columns=["Vehicle_type"],
    drop_first=True
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)


# ============================================================
# HANDLER API UNTUK VERCEL
# ============================================================

class handler(BaseHTTPRequestHandler):

    def _send_json(self, status_code, data):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))

    def do_OPTIONS(self):
        self._send_json(200, {"message": "OK"})

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)

            body = json.loads(post_data.decode("utf-8"))

            input_df = pd.DataFrame({
                "Vehicle_type": [body.get("vehicle_type")],
                "Engine_size": [float(body.get("engine_size"))],
                "Horsepower": [float(body.get("horsepower"))],
                "Wheelbase": [float(body.get("wheelbase"))],
                "Width": [float(body.get("width"))],
                "Length": [float(body.get("length"))],
                "Curb_weight": [float(body.get("curb_weight"))],
                "Fuel_capacity": [float(body.get("fuel_capacity"))],
                "Fuel_efficiency": [float(body.get("fuel_efficiency"))],
                "Power_perf_factor": [float(body.get("power_perf_factor"))]
            })

            input_encoded = pd.get_dummies(
                input_df,
                columns=["Vehicle_type"],
                drop_first=True
            )

            input_encoded = input_encoded.reindex(
                columns=X.columns,
                fill_value=0
            )

            prediction = model.predict(input_encoded)[0]

            result = {
                "prediction": round(float(prediction), 2),
                "prediction_text": f"${prediction:,.2f}K",
                "description": f"Harga mobil diperkirakan sebesar {prediction:,.2f} ribu dolar."
            }

            self._send_json(200, result)

        except Exception as e:
            self._send_json(500, {
                "error": str(e)
            })

    def do_GET(self):
        self._send_json(200, {
            "message": "API prediksi harga mobil aktif. Gunakan method POST."
        })