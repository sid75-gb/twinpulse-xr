# TwinPulse XR

AI-driven **WebXR Industrial Digital Twin** for predictive maintenance, spatial root-cause localization, and closed-loop What-If process optimization (**Realms 2.0 National XR Hackathon — Track IND-02**).

## Industrial Problems Addressed
- **Rising Recovery Times:** Replaces flat 2D SCADA charts with **Exploded X-Ray 3D CAD inspection** mapped directly to internal rotating components (`SKF 6207` bearings, impeller, mechanical seal chamber, and 3-phase stator).
- **The 69% Centrifugal Pump Seal-Symptom Trap:** Visualizes **Root-Cause (Red) → Secondary Cascade Risk (Amber)** so technicians fix upstream bearing wear or cavitation instead of repeatedly replacing failed mechanical seals.
- **Alert Fatigue & Black-Box Distrust:** Combines a two-stage ML engine with real-time **Explainable AI (XAI)** baseline z-score drivers and one-click **Auditable Work-Order (.json + SQLite)** export after safe What-If derating.

## System Architecture & Tech Stack
- **WebXR Frontend:** React 19, Vite, Three.js, `@react-three/fiber`, `@react-three/drei`, `@react-three/xr`
- **Predictive ML & XAI Backend:** Python 3.13, FastAPI, Uvicorn, Scikit-learn, Pandas, Joblib, SQLite
- **3D Asset:** Multi-part industrial centrifugal pump CAD assembly (`pump.glb`, ~4.13 MB, 69 named sub-meshes)
- **Validation Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset (10,000 rows)

## Model Validation Metrics (Held-Out 20% Test Split)
| Metric | Result |
|---|---|
| Stage 1 Failure Detection ROC-AUC | **0.9841** |
| Stage 1 Failure Detection F1-Score | **0.8112** |
| Two-Stage Overall Test Accuracy | **99%** |
| Cavitation / Power Overload F1 | **1.00** |
| Thermal Overload F1 | **0.95** |

## Quick Start

### 1. Backend (FastAPI ML + XAI Engine)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install fastapi "uvicorn[standard]" scikit-learn pandas numpy joblib
python backend\app\train_model.py
uvicorn backend.app.main:app --reload --port 8000