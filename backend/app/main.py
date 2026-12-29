import asyncio
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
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
BASE_BIN_MODEL = ARTIFACT.get("base_binary_model", BIN_MODEL)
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
        "torque_nm": 46.0,
        "air_temp_k": 298.8,
        "process_temp_k": 309.5,
        "tool_wear_min": 240.0,
    },
    "Cavitation_Torque": {
        "label": "Impeller Cavitation / Power Overload",
        "machine_type": "M",
        "rpm": 1950,
        "torque_nm": 62.0,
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
    with sqlite3.connect(DB_PATH) as conn:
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


def _build_row(
    machine_type: str,
    rpm: float,
    torque_nm: float,
    air_temp_k: float,
    process_temp_k: float,
    tool_wear_min: float,
) -> dict:
    temp_delta = round(process_temp_k - air_temp_k, 2)
    power_w = torque_nm * (rpm * 2.0 * np.pi / 60.0)
    strain_index = torque_nm * tool_wear_min
    return {
        "Type_Code": TYPE_MAP[machine_type],
        "Air temperature [K]": air_temp_k,
        "Process temperature [K]": process_temp_k,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque_nm,
        "Tool wear [min]": tool_wear_min,
        "Temp_Delta_K": temp_delta,
        "Power_W": power_w,
        "Strain_Index": strain_index,
    }


def _estimate_rul(fail_prob: float, tool_wear_min: float) -> int:
    wear_factor = max(0.2, 1.0 - (tool_wear_min / 280.0))
    return max(4, int(round((1.0 - fail_prob) * 320 * wear_factor + 4)))


def _pump_hydraulics(rpm: float, power_w: float) -> dict:
    """Centrifugal pump affinity laws & NPSH cavitation margin (ref: 1550 RPM, 120 m3/h, 42 m)."""
    ratio = rpm / 1550.0
    flow_m3h = 120.0 * ratio
    head_m = 42.0 * (ratio ** 2)
    npsh_required_m = 3.2 * (ratio ** 2)
    npsh_margin_m = 6.5 - npsh_required_m
    hydraulic_w = 1000.0 * 9.81 * (flow_m3h / 3600.0) * head_m
    eff_pct = min(92.0, max(15.0, (hydraulic_power_w := hydraulic_w) / max(power_w, 1.0) * 100.0))
    return {
        "flow_m3h": round(flow_m3h, 1),
        "head_m": round(head_m, 1),
        "npsh_margin_m": round(npsh_margin_m, 2),
        "hydraulic_eff_pct": round(eff_pct, 1),
    }


def _estimate_vibration_iso10816(rpm: float, torque_nm: float, tool_wear_min: float, fail_prob: float) -> dict:
    """Estimate RMS vibration velocity (mm/s) and ISO 10816-3 severity zone (Class II medium pump)."""
    base_rms = 1.1 + 0.0008 * max(0.0, rpm - 1400.0) + 0.018 * max(0.0, torque_nm - 35.0)
    wear_rms = (tool_wear_min / 250.0) * 2.4
    fault_rms = fail_prob * 4.8
    vib_rms = round(base_rms + wear_rms + fault_rms, 2)
    if vib_rms <= 1.8:
        zone = "Zone A (Good)"
    elif vib_rms <= 4.5:
        zone = "Zone B (Satisfactory)"
    elif vib_rms <= 7.1:
        zone = "Zone C (Unsatisfactory)"
    else:
        zone = "Zone D (Unacceptable)"
    return {"vibration_mm_s": vib_rms, "iso_10816_zone": zone}


def _compute_local_contributions(x_vec: np.ndarray) -> dict[str, float]:
    """Exact Saabas tree-path local feature contributions on the RandomForest failure detector."""
    estimators = getattr(BASE_BIN_MODEL, "estimators_", None)
    if not estimators:
        return {}
    contribs = np.zeros(len(FEATURE_COLS), dtype=np.float64)
    for est in estimators:
        tree = est.tree_
        node = 0
        while tree.children_left[node] != -1:
            feat_idx = int(tree.feature[node])
            thresh = float(tree.threshold[node])
            parent_val = tree.value[node][0]
            parent_p = float(parent_val[1] / max(parent_val.sum(), 1e-9))
            nxt = int(tree.children_left[node] if x_vec[feat_idx] <= thresh else tree.children_right[node])
            child_val = tree.value[nxt][0]
            child_p = float(child_val[1] / max(child_val.sum(), 1e-9))
            contribs[feat_idx] += child_p - parent_p
            node = nxt
    contribs = (contribs / len(estimators)) * 100.0
    return {col: round(float(contribs[i]), 2) for i, col in enumerate(FEATURE_COLS)}


@app.post("/api/predict")
def predict(data: TelemetryInput):
    row_dict = _build_row(
        data.machine_type,
        data.rpm,
        data.torque_nm,
        data.air_temp_k,
        data.process_temp_k,
        data.tool_wear_min,
    )
    X = pd.DataFrame([row_dict], columns=FEATURE_COLS)

    # Stage 1: Calibrated binary failure probability
    fail_prob = float(BIN_MODEL.predict_proba(X)[0][1])
    risk_pct = round(fail_prob * 100.0, 1)

    # Stage 2: Fault-mode classification when risk crosses alert threshold (> 35%, aligned with is_safe)
    if fail_prob > 0.35:
        fault_mode = str(MODE_MODEL.predict(X)[0])
        mode_probs = {
            str(cls): round(float(p) * 100.0, 1)
            for cls, p in zip(MODE_MODEL.classes_, MODE_MODEL.predict_proba(X)[0])
        }
    else:
        fault_mode = "Healthy"
        mode_probs = {"Healthy": round((1.0 - fail_prob) * 100.0, 1)}

    # Local tree-path SHAP-style directional contributions + baseline z-score
    local_contribs = _compute_local_contributions(X.iloc[0].to_numpy(dtype=np.float64))
    drivers = []
    for col in FEATURE_COLS:
        if col == "Type_Code":
            continue
        mean = BASELINE[col]["mean"]
        std = BASELINE[col]["std"] or 1.0
        val = float(row_dict[col])
        z = (val - mean) / std
        shap_pp = local_contribs.get(col, 0.0)
        score = abs(shap_pp) if local_contribs else abs(z) * float(IMPORTANCES.get(col, 0.05))
        drivers.append(
            {
                "feature": col,
                "value": round(val, 2),
                "healthy_mean": round(mean, 2),
                "z_score": round(z, 2),
                "shap_pp": shap_pp,
                "impact_score": round(score, 4),
            }
        )
    drivers.sort(key=lambda d: d["impact_score"], reverse=True)

    rul_hours = _estimate_rul(fail_prob, data.tool_wear_min)
    diag = CASCADE_CATALOG.get(fault_mode, CASCADE_CATALOG["General_Anomaly"])
    hydraulics = _pump_hydraulics(data.rpm, row_dict["Power_W"])
    vibration = _estimate_vibration_iso10816(data.rpm, data.torque_nm, data.tool_wear_min, fail_prob)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "risk_pct": risk_pct,
        "fault_mode": fault_mode,
        "mode_probabilities": mode_probs,
        "rul_hours": rul_hours,
        "is_safe": risk_pct <= 35.0,
        "derived_physics": {
            "power_kw": round(row_dict["Power_W"] / 1000.0, 2),
            "temp_delta_k": row_dict["Temp_Delta_K"],
            "strain_index": round(row_dict["Strain_Index"], 1),
            **hydraulics,
            **vibration,
        },
        "top_drivers": drivers[:3],
        "diagnostics": diag,
    }


@app.post("/api/optimize")
def optimize_setpoint(data: TelemetryInput):
    """Find the highest-throughput safe operating setpoint via vectorized ML grid search."""
    current_row = _build_row(
        data.machine_type,
        data.rpm,
        data.torque_nm,
        data.air_temp_k,
        data.process_temp_k,
        data.tool_wear_min,
    )
    current_prob = float(BIN_MODEL.predict_proba(pd.DataFrame([current_row], columns=FEATURE_COLS))[0][1])
    current_risk = round(current_prob * 100.0, 1)
    current_power_kw = round(current_row["Power_W"] / 1000.0, 2)
    current_rul = _estimate_rul(current_prob, data.tool_wear_min)

    rpm_grid = [1300, 1400, 1500, 1550, 1650, 1750, 1850]
    torque_grid = [24.0, 28.0, 32.0, 36.0, 38.0, 40.0, 42.0, 46.0]
    current_delta = round(data.process_temp_k - data.air_temp_k, 1)
    delta_grid = sorted({max(9.5, min(12.0, current_delta)), 10.3, 11.0})

    candidates = []
    rows = []
    for r in rpm_grid:
        for tq in torque_grid:
            for dt in delta_grid:
                pt = round(data.air_temp_k + dt, 1)
                candidates.append((r, tq, pt))
                rows.append(_build_row(data.machine_type, r, tq, data.air_temp_k, pt, data.tool_wear_min))

    probs = BIN_MODEL.predict_proba(pd.DataFrame(rows, columns=FEATURE_COLS))[:, 1]

    # Prefer safe candidates (risk <= 20%, fallback <= 35%) with maximum mechanical power
    best_idx = None
    for threshold in (0.20, 0.35):
        valid = [i for i, p in enumerate(probs) if p <= threshold]
        if valid:
            best_idx = max(valid, key=lambda i: (rows[i]["Power_W"], -float(probs[i])))
            break
    if best_idx is None:
        best_idx = int(np.argmin(probs))

    opt_rpm, opt_torque, opt_pt = candidates[best_idx]
    opt_prob = float(probs[best_idx])
    opt_risk = round(opt_prob * 100.0, 1)
    opt_power_kw = round(rows[best_idx]["Power_W"] / 1000.0, 2)
    opt_rul = _estimate_rul(opt_prob, data.tool_wear_min)
    # Annualized energy delta (8,000 operating hrs/yr @ $0.12/kWh)
    delta_kw = max(0.0, current_power_kw - opt_power_kw)
    annual_kwh_saved = round(delta_kw * 8000.0, 0)
    annual_usd_saved = round(annual_kwh_saved * 0.12, 0)

    return {
        "optimized_input": {
            "machine_type": data.machine_type,
            "rpm": opt_rpm,
            "torque_nm": opt_torque,
            "air_temp_k": data.air_temp_k,
            "process_temp_k": opt_pt,
            "tool_wear_min": data.tool_wear_min,
        },
        "before": {"risk_pct": current_risk, "power_kw": current_power_kw, "rul_hours": current_rul},
        "after": {
            "risk_pct": opt_risk,
            "power_kw": opt_power_kw,
            "rul_hours": opt_rul,
            "is_safe": opt_risk <= 35.0,
        },
        "roi": {
            "rul_gain_hours": opt_rul - current_rul,
            "annual_kwh_saved": annual_kwh_saved,
            "annual_usd_saved": annual_usd_saved,
        },
        "recommendation": (
            f"Set {opt_rpm} RPM / {opt_torque} Nm (ΔT {round(opt_pt - data.air_temp_k, 1)} K): "
            f"risk {current_risk}% → {opt_risk}%, RUL {current_rul}h → {opt_rul}h"
            + (f", est. ${int(annual_usd_saved):,}/yr saved." if annual_usd_saved > 0 else ".")
        ),
    }


@app.post("/api/work-orders")
def save_work_order(wo: WorkOrderPayload):
    ts = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO work_orders (id, timestamp_utc, fault_mode, risk_pct, rul_hours, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
            (wo.work_order_id, ts, wo.fault_mode, wo.risk_pct, wo.rul_hours, json.dumps(wo.payload)),
        )
    return {"saved": True, "work_order_id": wo.work_order_id, "logged_at": ts}


@app.get("/api/work-orders")
def list_work_orders():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, timestamp_utc, fault_mode, risk_pct, rul_hours, payload_json FROM work_orders ORDER BY timestamp_utc DESC LIMIT 20"
        ).fetchall()
    return [
        {
            "id": r[0],
            "timestamp_utc": r[1],
            "fault_mode": r[2],
            "risk_pct": r[3],
            "rul_hours": r[4],
            "payload": json.loads(r[5]),
        }
        for r in rows
    ]


@app.delete("/api/work-orders/{wo_id}")
def delete_work_order(wo_id: str):
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("DELETE FROM work_orders WHERE id = ?", (wo_id,))
    return {"deleted": cur.rowcount > 0, "work_order_id": wo_id}


@app.websocket("/ws/telemetry")
async def telemetry_stream(websocket: WebSocket):
    """Stream simulated plant telemetry & live ML predictions every second."""
    await websocket.accept()
    tick = 0
    try:
        while True:
            phase = (tick // 8) % 4
            keys = ("Healthy", "Bearing_Wear", "Cavitation_Torque", "Thermal_Overload")
            base = SCENARIO_PRESETS[keys[phase]]
            jitter = math.sin(tick * 0.7)
            sample = TelemetryInput(
                machine_type=base["machine_type"],
                rpm=round(base["rpm"] + jitter * 22.0, 1),
                torque_nm=round(base["torque_nm"] + math.cos(tick * 0.5) * 1.4, 1),
                air_temp_k=base["air_temp_k"],
                process_temp_k=round(base["process_temp_k"] + jitter * 0.15, 1),
                tool_wear_min=base["tool_wear_min"],
            )
            pred = predict(sample)
            await websocket.send_json({"telemetry": sample.model_dump(), "prediction": pred})
            tick += 1
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return