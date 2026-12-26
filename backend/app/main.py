import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "data" / "work_orders.db"

# Load trained two-stage ML artifact + metrics once at startup
ARTIFACT = joblib.load(MODELS_DIR / "twinpulse_model.joblib")
METRICS = json.loads((MODELS_DIR / "metrics.json").read_text())

FEATURE_COLS = ARTIFACT["feature_cols"]
BIN_MODEL = ARTIFACT["binary_model"]
MODE_MODEL = ARTIFACT["mode_model"]
IMPORTANCES = ARTIFACT["feature_importances"]
BASELINE = ARTIFACT["healthy_baseline"]

TYPE_MAP = {"L": 0, "M": 1, "H": 2}

CASCADE_CATALOG = {
    "Healthy": {
        "root_component": "None — Nominal Operating Envelope",
        "secondary_risk": "All subsystems within ISO 10816 vibration & thermal thresholds.",
        "prescriptive_action": "Maintain standard condition-monitoring schedule.",
        "safe_target": "Current setpoint is optimal.",
    },
    "Bearing_Wear": {
        "root_component": "SKF 6207 Ball Bearings (Red)",
        "secondary_risk": "Mechanical Seal Chamber & Packing Set (Amber) — 69% of pump failures surface at the seal due to bearing radial play.",
        "prescriptive_action": "Derate load torque <= 36 Nm & schedule SKF 6207 bearing inspection before seal breach.",
        "safe_target": "Wear < 190 min | Torque <= 36 Nm",
    },
    "Cavitation_Torque": {
        "root_component": "Pump Impeller & Wear Rings (Red)",
        "secondary_risk": "Mechanical Seal Chamber & Volute Casing (Amber) — cavitation pressure spikes fracture mechanical seals.",
        "prescriptive_action": "Lower RPM to <= 1500 and Torque <= 42 Nm to bring power under 9.0 kW; check suction line.",
        "safe_target": "Power < 8.5 kW (RPM <= 1500, Torque <= 42 Nm)",
    },
    "Thermal_Overload": {
        "root_component": "3-Phase Motor Stator (Red)",
        "secondary_risk": "Drive Coupling & Drive-End Bearing (Amber) — thermal shaft expansion causes coupling misalignment.",
        "prescriptive_action": "Increase cooling delta >= 9.5 K or raise RPM >= 1450 to restore heat dissipation.",
        "safe_target": "Temp Delta >= 9.5 K | RPM >= 1450",
    },
    "General_Anomaly": {
        "root_component": "Multi-Subsystem Mechanical Stress (Red)",
        "secondary_risk": "Seal Chamber & Coupling Assembly (Amber) — elevated off-nominal stress detected.",
        "prescriptive_action": "Perform manual vibration spot-check and reduce load by 15%.",
        "safe_target": "RPM ~ 1500 | Torque <= 38 Nm",
    },
}

# Operating presets drawn from real AI4I 2020 physics envelopes
SCENARIO_PRESETS = {
    "Healthy": {
        "label": "Healthy Baseline",
        "machine_type": "M",
        "rpm": 1550,
        "torque_nm": 38.0,
        "air_temp_k": 298.5,
        "process_temp_k": 308.8,
        "tool_wear_min": 45.0,
    },
    "Bearing_Wear": {
        "label": "Bearing Wear (SKF 6207 → Seal)",
        "machine_type": "L",
        "rpm": 1520,
        "torque_nm": 43.0,
        "air_temp_k": 298.8,
        "process_temp_k": 309.5,
        "tool_wear_min": 232.0,
    },
    "Cavitation_Torque": {
        "label": "Impeller Cavitation / Power Overload",
        "machine_type": "M",
        "rpm": 1950,
        "torque_nm": 58.0,
        "air_temp_k": 299.5,
        "process_temp_k": 309.8,
        "tool_wear_min": 120.0,
    },
    "Thermal_Overload": {
        "label": "Motor Thermal Overload (Stator → Coupling)",
        "machine_type": "M",
        "rpm": 1300,
        "torque_nm": 52.0,
        "air_temp_k": 302.6,
        "process_temp_k": 310.2,
        "tool_wear_min": 95.0,
    },
}


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS work_orders (
            id TEXT PRIMARY KEY,
            timestamp_utc TEXT NOT NULL,
            fault_mode TEXT NOT NULL,
            risk_pct REAL NOT NULL,
            rul_hours INTEGER NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


init_db()

app = FastAPI(title="TwinPulse XR Predictive Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TelemetryInput(BaseModel):
    machine_type: Literal["L", "M", "H"] = "M"
    rpm: float = Field(1550.0, ge=900, le=2900)
    torque_nm: float = Field(38.0, ge=5, le=90)
    air_temp_k: float = Field(298.5, ge=290, le=310)
    process_temp_k: float = Field(308.8, ge=295, le=325)
    tool_wear_min: float = Field(45.0, ge=0, le=260)


class WorkOrderPayload(BaseModel):
    work_order_id: str
    fault_mode: str
    risk_pct: float
    rul_hours: int
    payload: dict


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "metrics": METRICS}


@app.get("/api/presets")
def get_presets():
    return SCENARIO_PRESETS


@app.post("/api/predict")
def predict(data: TelemetryInput):
    temp_delta = round(data.process_temp_k - data.air_temp_k, 2)
    power_w = data.torque_nm * (data.rpm * 2.0 * np.pi / 60.0)
    strain_index = data.torque_nm * data.tool_wear_min

    row_dict = {
        "Type_Code": TYPE_MAP[data.machine_type],
        "Air temperature [K]": data.air_temp_k,
        "Process temperature [K]": data.process_temp_k,
        "Rotational speed [rpm]": data.rpm,
        "Torque [Nm]": data.torque_nm,
        "Tool wear [min]": data.tool_wear_min,
        "Temp_Delta_K": temp_delta,
        "Power_W": power_w,
        "Strain_Index": strain_index,
    }
    X = pd.DataFrame([row_dict], columns=FEATURE_COLS)

    # Stage 1: Binary failure probability
    fail_prob = float(BIN_MODEL.predict_proba(X)[0][1])
    risk_pct = round(fail_prob * 100.0, 1)

    # Stage 2: Fault-mode classification when risk crosses alert threshold
    if fail_prob >= 0.40:
        fault_mode = str(MODE_MODEL.predict(X)[0])
        mode_probs = {
            str(cls): round(float(p) * 100.0, 1)
            for cls, p in zip(MODE_MODEL.classes_, MODE_MODEL.predict_proba(X)[0])
        }
    else:
        fault_mode = "Healthy"
        mode_probs = {"Healthy": round((1.0 - fail_prob) * 100.0, 1)}

    # Explainable AI drivers: z-score deviation from healthy baseline weighted by model importance
    drivers = []
    for col in FEATURE_COLS:
        if col == "Type_Code":
            continue
        mean = BASELINE[col]["mean"]
        std = BASELINE[col]["std"] or 1.0
        val = float(row_dict[col])
        z = (val - mean) / std
        score = abs(z) * float(IMPORTANCES.get(col, 0.05))
        drivers.append(
            {
                "feature": col,
                "value": round(val, 2),
                "healthy_mean": round(mean, 2),
                "z_score": round(z, 2),
                "impact_score": round(score, 4),
            }
        )
    drivers.sort(key=lambda d: d["impact_score"], reverse=True)

    # Estimated Remaining Useful Life (hours) inversely scaled to ML failure probability + wear
    wear_factor = max(0.2, 1.0 - (data.tool_wear_min / 280.0))
    rul_hours = max(4, int(round((1.0 - fail_prob) * 320 * wear_factor + 4)))

    diag = CASCADE_CATALOG.get(fault_mode, CASCADE_CATALOG["General_Anomaly"])

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "risk_pct": risk_pct,
        "fault_mode": fault_mode,
        "mode_probabilities": mode_probs,
        "rul_hours": rul_hours,
        "is_safe": risk_pct <= 35.0,
        "derived_physics": {
            "power_kw": round(power_w / 1000.0, 2),
            "temp_delta_k": temp_delta,
            "strain_index": round(strain_index, 1),
        },
        "top_drivers": drivers[:3],
        "diagnostics": diag,
    }


@app.post("/api/work-orders")
def save_work_order(wo: WorkOrderPayload):
    ts = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT OR REPLACE INTO work_orders (id, timestamp_utc, fault_mode, risk_pct, rul_hours, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
        (wo.work_order_id, ts, wo.fault_mode, wo.risk_pct, wo.rul_hours, json.dumps(wo.payload)),
    )
    conn.commit()
    conn.close()
    return {"saved": True, "work_order_id": wo.work_order_id, "logged_at": ts}


@app.get("/api/work-orders")
def list_work_orders():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, timestamp_utc, fault_mode, risk_pct, rul_hours FROM work_orders ORDER BY timestamp_utc DESC LIMIT 20"
    ).fetchall()
    conn.close()
    return [
        {"id": r[0], "timestamp_utc": r[1], "fault_mode": r[2], "risk_pct": r[3], "rul_hours": r[4]}
        for r in rows
    ]