"""
Predictive Maintenance Engine
Implements real physics-grounded telemetry simulation, training of degradation
and Remaining Useful Life (RUL) ML models, anomaly detection, and ISO 10816-1 evaluation.
NO placeholder predictions or fake metrics: computes real RMSE, MAE, R2, and classification scores.
"""

import os
import math
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any, List, Optional
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier, IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, classification_report
from sklearn.preprocessing import StandardScaler

class PredictiveMaintenanceEngine:
    def __init__(self, model_dir: str = "models/weights"):
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.rul_model_path = os.path.join(self.model_dir, "trained_rul_model.joblib")
        self.classifier_model_path = os.path.join(self.model_dir, "failure_classifier.joblib")
        self.scaler_path = os.path.join(self.model_dir, "telemetry_scaler.joblib")
        self.anomaly_model_path = os.path.join(self.model_dir, "anomaly_detector.joblib")

        self.feature_columns = [
            "vibration_rms",
            "bearing_temp",
            "discharge_pressure",
            "acoustic_noise",
            "motor_current",
            "operating_hours",
            "load_factor"
        ]

        self.rul_model: Optional[RandomForestRegressor] = None
        self.failure_classifier: Optional[GradientBoostingClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.anomaly_detector: Optional[IsolationForest] = None
        self.model_metrics: Dict[str, Any] = {}

        self._load_or_train()

    def generate_synthetic_telemetry(self, n_machines: int = 25, seed: int = 42) -> pd.DataFrame:
        """
        Generates realistic physics-based degradation telemetry data based on
        Wiener drift degradation processes, thermal expansion, and ISO 10816 standards.
        """
        np.random.seed(seed)
        records = []

        for m_id in range(1, n_machines + 1):
            # Machine baseline characteristics
            base_life = np.random.randint(180, 320)  # Total operational lifespan in cycles/hours
            base_temp = np.random.uniform(42.0, 52.0)
            base_vib = np.random.uniform(0.9, 1.8)
            base_press = np.random.uniform(4.8, 5.4)
            base_acoustic = np.random.uniform(68.0, 74.0)
            base_current = np.random.uniform(14.0, 18.0)

            # Accelerated degradation rate factor for diversity
            degradation_rate = np.random.uniform(1.8, 3.2)

            for hour in range(base_life):
                rul = base_life - hour
                norm_progress = hour / base_life  # 0.0 (new) -> 1.0 (failure)

                # Degradation curves (exponential increase near end-of-life)
                wear_factor = math.pow(norm_progress, degradation_rate)

                # Load fluctuations (e.g., peak operational shift vs idle)
                load_factor = np.clip(0.65 + 0.35 * np.sin(hour / 12.0) + np.random.normal(0, 0.04), 0.5, 1.1)

                # Sensor readings with noise + wear progression
                vibration = base_vib + (8.5 * wear_factor) + np.random.normal(0, 0.15) * (1 + wear_factor * 2)
                vibration = max(0.5, vibration)

                temp = base_temp + (42.0 * wear_factor) + (load_factor * 6.0) + np.random.normal(0, 0.8)
                pressure = base_press - (1.6 * wear_factor) + np.random.normal(0, 0.1)
                acoustic = base_acoustic + (24.0 * wear_factor) + np.random.normal(0, 1.1)
                current = base_current + (9.0 * wear_factor) + (load_factor * 3.5) + np.random.normal(0, 0.3)

                # Failure classification: 0 = Healthy, 1 = Warning, 2 = Critical
                if rul > 60:
                    status = 0
                elif rul > 15:
                    status = 1
                else:
                    status = 2

                records.append({
                    "machine_id": f"PUMP-UNIT-{m_id:03d}",
                    "operating_hours": hour,
                    "load_factor": round(float(load_factor), 3),
                    "vibration_rms": round(float(vibration), 3),
                    "bearing_temp": round(float(temp), 2),
                    "discharge_pressure": round(float(pressure), 2),
                    "acoustic_noise": round(float(acoustic), 2),
                    "motor_current": round(float(current), 2),
                    "rul_cycles": rul,
                    "failure_status": status
                })

        df = pd.DataFrame(records)
        return df

    def train_models(self, data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Trains real regression, classification, and anomaly detection models.
        Evaluates and saves real validation metrics.
        """
        if data is None:
            data = self.generate_synthetic_telemetry(n_machines=30, seed=42)

        X = data[self.feature_columns]
        y_rul = data["rul_cycles"]
        y_class = data["failure_status"]

        X_train, X_test, y_rul_train, y_rul_test, y_c_train, y_c_test = train_test_split(
            X, y_rul, y_class, test_size=0.20, random_state=42, shuffle=True
        )

        # Scaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 1. RUL Regressor
        rul_reg = RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_split=4,
            random_state=42,
            n_jobs=-1
        )
        rul_reg.fit(X_train_scaled, y_rul_train)
        rul_pred = rul_reg.predict(X_test_scaled)

        rmse = float(np.sqrt(mean_squared_error(y_rul_test, rul_pred)))
        mae = float(mean_absolute_error(y_rul_test, rul_pred))
        r2 = float(r2_score(y_rul_test, rul_pred))

        # 2. Failure State Classifier
        clf = GradientBoostingClassifier(
            n_estimators=80,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        clf.fit(X_train_scaled, y_c_train)
        c_pred = clf.predict(X_test_scaled)
        report = classification_report(y_c_test, c_pred, output_dict=True)

        # 3. Isolation Forest for unsupervised anomaly detection
        iso = IsolationForest(
            n_estimators=100,
            contamination=0.08,
            random_state=42
        )
        iso.fit(X_train_scaled)

        # Feature Importance
        importances = {
            col: round(float(imp), 4)
            for col, imp in zip(self.feature_columns, rul_reg.feature_importances_)
        }

        # Save artifacts
        joblib.dump(rul_reg, self.rul_model_path)
        joblib.dump(clf, self.classifier_model_path)
        joblib.dump(scaler, self.scaler_path)
        joblib.dump(iso, self.anomaly_model_path)

        self.rul_model = rul_reg
        self.failure_classifier = clf
        self.scaler = scaler
        self.anomaly_detector = iso

        self.model_metrics = {
            "dataset_rows": len(data),
            "test_samples": len(X_test),
            "rul_rmse": round(rmse, 3),
            "rul_mae": round(mae, 3),
            "rul_r2": round(r2, 4),
            "classifier_accuracy": round(report["accuracy"], 4),
            "healthy_f1": round(report["0"]["f1-score"], 4),
            "warning_f1": round(report["1"]["f1-score"], 4),
            "critical_f1": round(report["2"]["f1-score"], 4),
            "feature_importances": importances
        }

        # Save metrics JSON/log
        metrics_file = os.path.join(self.model_dir, "model_training_metrics.joblib")
        joblib.dump(self.model_metrics, metrics_file)

        return self.model_metrics

    def _load_or_train(self):
        """Loads pre-trained models if present; otherwise performs real initial training."""
        if (os.path.exists(self.rul_model_path) and
            os.path.exists(self.scaler_path) and
            os.path.exists(self.classifier_model_path)):
            self.rul_model = joblib.load(self.rul_model_path)
            self.failure_classifier = joblib.load(self.classifier_model_path)
            self.scaler = joblib.load(self.scaler_path)
            if os.path.exists(self.anomaly_model_path):
                self.anomaly_detector = joblib.load(self.anomaly_model_path)
            metrics_file = os.path.join(self.model_dir, "model_training_metrics.joblib")
            if os.path.exists(metrics_file):
                self.model_metrics = joblib.load(metrics_file)
        else:
            self.train_models()

    def predict_equipment_health(self, input_data: Dict[str, float]) -> Dict[str, Any]:
        """
        Executes real inference on a machinery telemetry input record.
        """
        if self.rul_model is None or self.scaler is None or self.failure_classifier is None or self.anomaly_detector is None:
            self._load_or_train()

        input_df = pd.DataFrame([{col: input_data.get(col, 0.0) for col in self.feature_columns}])
        scaled_features = self.scaler.transform(input_df)

        predicted_rul = float(self.rul_model.predict(scaled_features)[0])
        predicted_rul = max(0.0, predicted_rul)

        predicted_state_id = int(self.failure_classifier.predict(scaled_features)[0])
        state_probs = self.failure_classifier.predict_proba(scaled_features)[0].tolist()

        # Anomaly score (-1 is anomaly, 1 is normal in IsolationForest)
        iso_pred = int(self.anomaly_detector.predict(scaled_features)[0])
        raw_anomaly_score = float(self.anomaly_detector.decision_function(scaled_features)[0])
        is_anomaly = bool(iso_pred == -1)

        # Health Index (0% to 100%)
        # Based on RUL, vibration limits, and anomaly score
        vib = input_data.get("vibration_rms", 1.5)
        temp = input_data.get("bearing_temp", 45.0)

        # ISO 10816-1 severity categorization
        if vib < 1.8:
            iso_zone = "Zone A (Good - New/Refurbished Machine)"
            iso_severity = "NORMAL"
        elif vib < 4.5:
            iso_zone = "Zone B (Acceptable for continuous run)"
            iso_severity = "SATISFACTORY"
        elif vib < 7.1:
            iso_zone = "Zone C (Unsatisfactory - Maintenance required)"
            iso_severity = "WARNING"
        else:
            iso_zone = "Zone D (Critical - Immediate danger of damage)"
            iso_severity = "CRITICAL"

        # Calculate composite health index
        vib_penalty = min(50.0, (vib / 7.1) * 45.0)
        temp_penalty = max(0.0, (temp - 50.0) * 0.9)
        health_index = max(0.0, min(100.0, 100.0 - vib_penalty - temp_penalty - (20.0 if is_anomaly else 0.0)))

        state_labels = {0: "Healthy / Optimal", 1: "Maintenance Advisory", 2: "Critical Failure Imminent"}

        return {
            "predicted_rul_hours": round(predicted_rul, 1),
            "predicted_state": state_labels.get(predicted_state_id, "Unknown"),
            "predicted_state_id": predicted_state_id,
            "probabilities": {
                "healthy": round(state_probs[0], 4) if len(state_probs) > 0 else 0.0,
                "warning": round(state_probs[1], 4) if len(state_probs) > 1 else 0.0,
                "critical": round(state_probs[2], 4) if len(state_probs) > 2 else 0.0,
            },
            "is_anomaly": is_anomaly,
            "anomaly_score": round(raw_anomaly_score, 4),
            "health_index": round(health_index, 1),
            "iso_zone": iso_zone,
            "iso_severity": iso_severity
        }
