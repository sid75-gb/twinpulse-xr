import { Suspense, useEffect, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { ContactShadows, Environment, Grid, OrbitControls } from '@react-three/drei'
import { createXRStore, useXR, XR } from '@react-three/xr'
import PumpTwin from './components/PumpTwin'

const xrStore = createXRStore({ foveation: 1 })
const API_BASE = import.meta.env.VITE_API_BASE || ''
const PRESET_KEYS = ['Healthy', 'Bearing_Wear', 'Cavitation_Torque', 'Thermal_Overload']
const XR_SCALES = [0.5, 1, 1.5]

function SceneBackdrop() {
  const isAR = useXR((s) => s.mode === 'immersive-ar')
  if (isAR) return null
  return (
    <>
      <color attach="background" args={['#0b101b']} />
      <ContactShadows position={[0, -0.04, 0]} opacity={0.55} scale={6} blur={2} />
      <Grid infiniteGrid fadeDistance={10} sectionColor="#1e3a5f" cellColor="#111c33" position={[0, -0.05, 0]} />
    </>
  )
}

const PART_LABELS = {
  'Casing pump:1': 'Centrifugal Pump Volute Casing',
  'Pump Impaller:1': 'Internal Impeller (Cavitation Monitor)',
  'DIN 625 SKF SKF 6207:1': 'SKF 6207 Drive-End Ball Bearing',
  'DIN 625 SKF SKF 6207:2': 'SKF 6207 Non-Drive Ball Bearing',
  'House Bearing:1': 'Bearing Housing Block',
  'Seal Chamber:1': 'Mechanical Seal Chamber',
  'Pump Protection:1': 'Coupling Safety Guard',
  'Coupling:1': 'Flexible Drive Coupling',
  '4722352:1': '3-Phase Induction Motor Stator',
  'Base Pump:1': 'Steel Channel Mounting Skid',
}

const DEFAULT_PRESETS = {
  Healthy: { machine_type: 'M', rpm: 1550, torque_nm: 38, air_temp_k: 298.5, process_temp_k: 308.8, tool_wear_min: 45 },
  Bearing_Wear: { machine_type: 'L', rpm: 1520, torque_nm: 46, air_temp_k: 298.8, process_temp_k: 309.5, tool_wear_min: 240 },
  Cavitation_Torque: { machine_type: 'M', rpm: 1950, torque_nm: 62, air_temp_k: 299.5, process_temp_k: 309.8, tool_wear_min: 120 },
  Thermal_Overload: { machine_type: 'M', rpm: 1300, torque_nm: 52, air_temp_k: 302.6, process_temp_k: 310.2, tool_wear_min: 95 },
}

export default function App() {
  const [exploded, setExploded] = useState(false)
  const [xray, setXray] = useState(false)
  const [presetKey, setPresetKey] = useState('Healthy')
  const [selectedPart, setSelectedPart] = useState('Pump Impaller:1')

  // Live sensor / What-If state
  const [machineType, setMachineType] = useState('M')
  const [rpm, setRpm] = useState(1550)
  const [torque, setTorque] = useState(38)
  const [airTempK, setAirTempK] = useState(298.5)
  const [processTempK, setProcessTempK] = useState(308.8)
  const [toolWear, setToolWear] = useState(45)

  // Live FastAPI ML response state
  const [apiOnline, setApiOnline] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [woStatus, setWoStatus] = useState('')
  const [optMessage, setOptMessage] = useState('')
  const [optimizing, setOptimizing] = useState(false)
  const [workOrders, setWorkOrders] = useState([])
  const [liveStream, setLiveStream] = useState(false)
  const [history, setHistory] = useState([])
  const [showWoDrawer, setShowWoDrawer] = useState(false)
  const [twinScale, setTwinScale] = useState(1)
  const [twinYaw, setTwinYaw] = useState(0)
  const [showXrControls, setShowXrControls] = useState(false)
  const [modelAuc, setModelAuc] = useState(0.9806)

  const appendHistory = (pred) => {
    setHistory((prev) => [...prev.slice(-29), { risk: pred.risk_pct ?? 0, power: pred.derived_physics?.power_kw ?? 0 }])
  }

  const fetchWorkOrders = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/work-orders`)
      if (res.ok) setWorkOrders(await res.json())
    } catch {
      // ignore when backend offline
    }
  }

  useEffect(() => {
    let active = true
    fetch(`${API_BASE}/api/work-orders`)
      .then((res) => (res.ok ? res.json() : []))
      .then((rows) => {
        if (active && Array.isArray(rows)) setWorkOrders(rows)
      })
      .catch(() => {})
    fetch(`${API_BASE}/health`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        const auc = data?.metrics?.binary_roc_auc
        if (active && typeof auc === 'number') setModelAuc(auc)
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [])

  // Live Plant Telemetry WebSocket stream when liveStream is enabled
  useEffect(() => {
    if (!liveStream) return undefined
    const wsBase = API_BASE
      ? API_BASE.replace(/^http/, 'ws')
      : `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}`
    const ws = new WebSocket(`${wsBase}/ws/telemetry`)
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data)
        const t = msg.telemetry
        const pred = msg.prediction
        if (t) {
          setMachineType(t.machine_type)
          setRpm(t.rpm)
          setTorque(t.torque_nm)
          setAirTempK(t.air_temp_k)
          setProcessTempK(t.process_temp_k)
          setToolWear(t.tool_wear_min)
        }
        if (pred) {
          setPrediction(pred)
          setApiOnline(true)
          appendHistory(pred)
        }
      } catch {
        // ignore malformed frame
      }
    }
    ws.onerror = () => setApiOnline(false)
    return () => ws.close()
  }, [liveStream])

  // Switch all telemetry sliders to a realistic AI4I 2020 fault envelope
  const applyPreset = (key) => {
    setPresetKey(key)
    setOptMessage('')
    const p = DEFAULT_PRESETS[key] || DEFAULT_PRESETS.Healthy
    setMachineType(p.machine_type)
    setRpm(p.rpm)
    setTorque(p.torque_nm)
    setAirTempK(p.air_temp_k)
    setProcessTempK(p.process_temp_k)
    setToolWear(p.tool_wear_min)
  }

  // Closed-loop ML process optimization: find highest-throughput safe setpoint
  const optimizeSetpoint = async () => {
    if (!apiOnline || optimizing) return
    setOptimizing(true)
    try {
      const res = await fetch(`${API_BASE}/api/optimize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          machine_type: machineType,
          rpm,
          torque_nm: torque,
          air_temp_k: airTempK,
          process_temp_k: processTempK,
          tool_wear_min: toolWear,
        }),
      })
      if (!res.ok) throw new Error('Optimize failed')
      const data = await res.json()
      const opt = data.optimized_input
      setRpm(opt.rpm)
      setTorque(opt.torque_nm)
      setProcessTempK(opt.process_temp_k)
      setOptMessage(data.recommendation)
    } catch {
      setOptMessage('Optimization unavailable (check API)')
    } finally {
      setOptimizing(false)
    }
  }

  // Call live FastAPI two-stage ML inference whenever any What-If parameter changes
  useEffect(() => {
    if (liveStream) return undefined
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: controller.signal,
          body: JSON.stringify({
            machine_type: machineType,
            rpm,
            torque_nm: torque,
            air_temp_k: airTempK,
            process_temp_k: processTempK,
            tool_wear_min: toolWear,
          }),
        })
        if (!res.ok) throw new Error('API error')
        const json = await res.json()
        setPrediction(json)
        setApiOnline(true)
        appendHistory(json)
      } catch (err) {
        if (err.name !== 'AbortError') setApiOnline(false)
      }
    }, 80)

    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [liveStream, machineType, rpm, torque, airTempK, processTempK, toolWear])

  const faultMode = prediction?.fault_mode ?? 'Healthy'
  const riskPct = prediction?.risk_pct ?? 0
  const rulHours = prediction?.rul_hours ?? 300
  const isSafe = prediction?.is_safe ?? true
  const powerKw = prediction?.derived_physics?.power_kw ?? Number(((torque * rpm * 2 * Math.PI) / 60000).toFixed(2))
  const flowM3h = prediction?.derived_physics?.flow_m3h ?? Number((120 * (rpm / 1550)).toFixed(1))
  const headM = prediction?.derived_physics?.head_m ?? Number((42 * (rpm / 1550) ** 2).toFixed(1))
  const npshMarginM = prediction?.derived_physics?.npsh_margin_m ?? Number((6.5 - 3.2 * (rpm / 1550) ** 2).toFixed(2))
  const hydraulicEffPct = prediction?.derived_physics?.hydraulic_eff_pct ?? 74.0
  const vibrationMmS = prediction?.derived_physics?.vibration_mm_s ?? 1.4
  const isoZone = prediction?.derived_physics?.iso_10816_zone ?? 'Zone A (Good)'
  const tempDelta = Number((processTempK - airTempK).toFixed(1))
  const secondaryModes = Object.entries(prediction?.mode_probabilities ?? {}).filter(
    ([mode, pct]) => mode !== faultMode && pct >= 15
  )
  const diag = prediction?.diagnostics ?? {
    root_component: 'Waiting for FastAPI ML Engine...',
    secondary_risk: 'Start uvicorn on port 8000 for live predictions.',
    prescriptive_action: 'Run: uvicorn backend.app.main:app --reload --port 8000',
    safe_target: '—',
  }
  const topDrivers = prediction?.top_drivers ?? []

  const deleteWorkOrder = async (woId) => {
    try {
      const res = await fetch(`${API_BASE}/api/work-orders/${encodeURIComponent(woId)}`, { method: 'DELETE' })
      if (res.ok) setWorkOrders((prev) => prev.filter((w) => w.id !== woId))
    } catch {
      // ignore
    }
  }

  const cyclePreset = () => {
    const idx = PRESET_KEYS.indexOf(presetKey)
    applyPreset(PRESET_KEYS[(idx + 1) % PRESET_KEYS.length])
  }

  const cycleScale = () => {
    const idx = XR_SCALES.indexOf(twinScale)
    setTwinScale(XR_SCALES[(idx + 1) % XR_SCALES.length])
  }

  const resetTransform = () => {
    setTwinScale(1)
    setTwinYaw(0)
  }

  const downloadJson = (filename, data) => {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    a.click()
    URL.revokeObjectURL(url)
  }

  const exportWorkOrder = async () => {
    const woId = `WO-${Date.now().toString().slice(-6)}`
    const payload = {
      work_order_id: woId,
      timestamp_utc: new Date().toISOString(),
      asset: 'Centrifugal Pump Skid (PUMP-SKID-01)',
      ml_engine: `TwinPulse Two-Stage RandomForest (ROC-AUC ${modelAuc.toFixed(4)})`,
      predicted_fault_mode: faultMode,
      predicted_failure_risk_pct: riskPct,
      estimated_rul_hours: rulHours,
      simulated_setpoint: {
        machine_type: machineType,
        rpm,
        torque_nm: torque,
        power_kw: powerKw,
        temp_delta_k: tempDelta,
        bearing_wear_min: toolWear,
      },
      explainable_top_drivers: topDrivers,
      root_cause_component: diag.root_component,
      secondary_cascade_risk: diag.secondary_risk,
      prescriptive_action: diag.prescriptive_action,
      selected_inspection_node: selectedPart,
    }

    // Download JSON file locally
    downloadJson(`${woId}_${faultMode}.json`, payload)

    // Persist audit record to FastAPI SQLite store
    if (apiOnline) {
      try {
        await fetch(`${API_BASE}/api/work-orders`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            work_order_id: woId,
            fault_mode: faultMode,
            risk_pct: riskPct,
            rul_hours: rulHours,
            payload,
          }),
        })
        setWoStatus(`Logged ${woId} to SQLite`)
        fetchWorkOrders()
        setTimeout(() => setWoStatus(''), 3000)
      } catch {
        setWoStatus('Exported locally')
      }
    }
  }

  return (
    <div style={{ width: '100vw', height: '100vh', background: '#0b101b', position: 'relative', overflow: 'hidden', fontFamily: 'Inter, system-ui, sans-serif' }}>
      {/* Top-Left Brand, Live ML Status & WebXR Launchers */}
      <div style={{ position: 'absolute', top: 16, left: 16, zIndex: 10, color: '#f1f5f9', background: 'rgba(15, 23, 42, 0.86)', backdropFilter: 'blur(10px)', padding: '12px 16px', borderRadius: 12, border: '1px solid rgba(56,189,248,0.28)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span style={{ fontSize: 18, fontWeight: 700, letterSpacing: 0.4 }}>
            TwinPulse <span style={{ color: '#38bdf8' }}>XR</span>
          </span>
          <span style={{ fontSize: 10, padding: '2px 7px', borderRadius: 99, fontWeight: 700, background: apiOnline ? 'rgba(22,163,74,0.25)' : 'rgba(220,38,38,0.25)', color: apiOnline ? '#4ade80' : '#f87171', border: `1px solid ${apiOnline ? '#22c55e' : '#ef4444'}` }}>
            {apiOnline ? 'ML ENGINE LIVE' : 'API OFFLINE'}
          </span>
        </div>
        <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 3 }}>
          IND-02 • Two-Stage Explainable Digital Twin (AUC {modelAuc.toFixed(4)})
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 10 }}>
          <button onClick={() => xrStore.enterVR()} style={btnStyle('#0284c7')}>Enter VR</button>
          <button onClick={() => xrStore.enterAR()} style={btnStyle('#0f766e')}>Enter AR</button>
          <button
            onClick={() => setLiveStream((v) => !v)}
            style={btnStyle(liveStream ? '#dc2626' : '#334155')}
          >
            {liveStream ? '● Live Plant' : 'What-If Mode'}
          </button>
          <button onClick={resetTransform} style={btnStyle('#1e293b')}>Reset 3D</button>
          <button
            onClick={() => setShowXrControls((v) => !v)}
            style={btnStyle(showXrControls ? '#2563eb' : '#1e293b')}
          >
            {showXrControls ? 'Hide 3D Controls' : '3D Controls'}
          </button>
        </div>
      </div>

      {/* Bottom-Left Root-Cause Cascade + Explainable AI (XAI) Card */}
      <div style={{ position: 'absolute', bottom: 16, left: 16, width: 420, zIndex: 10, color: '#e2e8f0', background: 'rgba(15, 23, 42, 0.90)', backdropFilter: 'blur(10px)', padding: 14, borderRadius: 12, border: `1px solid ${faultMode === 'Healthy' ? 'rgba(34,197,94,0.4)' : 'rgba(239,68,68,0.55)'}`, fontSize: 12, lineHeight: 1.5 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
          <span style={{ fontWeight: 700, color: faultMode === 'Healthy' ? '#4ade80' : '#f87171' }}>
            DIAGNOSIS: {faultMode.replace(/_/g, ' ').toUpperCase()}
          </span>
          <span style={{ fontSize: 11, color: '#94a3b8' }}>Safe Target: {diag.safe_target}</span>
        </div>

        <div><b style={{ color: '#fca5a5' }}>Root Cause:</b> {diag.root_component}</div>
        <div style={{ marginTop: 3 }}><b style={{ color: '#fcd34d' }}>Cascade Risk:</b> {diag.secondary_risk}</div>
        <div style={{ marginTop: 3 }}><b style={{ color: '#38bdf8' }}>Prescriptive Fix:</b> {diag.prescriptive_action}</div>

        {secondaryModes.length > 0 && (
          <div style={{ marginTop: 6, fontSize: 11, color: '#fbbf24' }}>
            <b>Overlap Alert:</b>{' '}
            {secondaryModes.map(([m, p]) => `${m.replace(/_/g, ' ')} (${p}%)`).join(' • ')}
          </div>
        )}

        {/* Explainable AI Drivers (Local Tree-Path Attribution + Z-Score) */}
        {topDrivers.length > 0 && (
          <div style={{ marginTop: 10, paddingTop: 8, borderTop: '1px solid rgba(148,163,184,0.2)' }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', letterSpacing: 0.6, marginBottom: 5 }}>
              LOCAL TREE-PATH XAI — TOP DRIVERS (SHAP-STYLE ΔRISK &amp; Z-SCORE)
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {topDrivers.map((d) => {
                const shapVal = d.shap_pp ?? 0
                return (
                  <div key={d.feature} style={{ background: 'rgba(30,41,59,0.9)', padding: '4px 8px', borderRadius: 6, fontSize: 11, border: '1px solid rgba(56,189,248,0.2)' }}>
                    <span style={{ color: '#cbd5e1' }}>{d.feature.split(' [')[0]}: </span>
                    <b style={{ color: shapVal > 0 ? '#fb7185' : '#4ade80' }}>
                      {shapVal >= 0 ? `+${shapVal}%` : `${shapVal}%`}
                    </b>
                    <span style={{ color: '#94a3b8', marginLeft: 4 }}>
                      ({d.z_score >= 0 ? `+${d.z_score}σ` : `${d.z_score}σ`})
                    </span>
                  </div>
                )
              })}
            </div>
          </div>
        )}

        {/* 30-Sample Risk Trajectory Sparkline */}
        {history.length > 1 && (
          <div style={{ marginTop: 8, paddingTop: 8, borderTop: '1px solid rgba(148,163,184,0.16)', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
            <span style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', letterSpacing: 0.5 }}>
              RISK TRAJECTORY ({history.length} FRAMES)
            </span>
            <svg width="180" height="26" viewBox="0 0 180 26" style={{ overflow: 'visible' }}>
              <polyline
                fill="none"
                stroke={riskPct >= 60 ? '#f87171' : riskPct > 35 ? '#fbbf24' : '#4ade80'}
                strokeWidth="2"
                points={history
                  .map((pt, i) => {
                    const x = (i / Math.max(1, history.length - 1)) * 180
                    const y = 24 - (Math.min(100, Math.max(0, pt.risk)) / 100) * 22
                    return `${x.toFixed(1)},${y.toFixed(1)}`
                  })
                  .join(' ')}
              />
            </svg>
          </div>
        )}
      </div>

      {/* Right Spatial Inspection & Closed-Loop What-If Sandbox */}
      <div style={{ position: 'absolute', top: 16, right: 16, width: 315, zIndex: 10, color: '#e2e8f0', background: 'rgba(15, 23, 42, 0.90)', backdropFilter: 'blur(10px)', padding: 16, borderRadius: 12, border: '1px solid rgba(148,163,184,0.25)', display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span style={{ fontSize: 13, fontWeight: 700, color: '#38bdf8' }}>WHAT-IF SANDBOX</span>
          <span style={{ fontSize: 11, padding: '2px 8px', borderRadius: 99, background: riskPct >= 60 ? '#dc2626' : riskPct > 35 ? '#d97706' : '#16a34a', fontWeight: 700 }}>
            RISK {riskPct}% • RUL {rulHours}h
          </span>
        </div>

        <div style={{ display: 'flex', gap: 8 }}>
          <button onClick={() => setExploded((v) => !v)} style={btnStyle(exploded ? '#2563eb' : '#334155', true)}>
            {exploded ? 'Assemble' : 'Explode View'}
          </button>
          <button onClick={() => setXray((v) => !v)} style={btnStyle(xray ? '#7c3aed' : '#334155', true)}>
            {xray ? 'Solid Casing' : 'X-Ray Casing'}
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: 8 }}>
          <div>
            <label style={labelStyle}>Telemetry Scenario</label>
            <select value={presetKey} onChange={(e) => applyPreset(e.target.value)} style={selectStyle}>
              <option value="Healthy">Healthy Baseline</option>
              <option value="Bearing_Wear">Bearing Wear (SKF 6207 → Seal)</option>
              <option value="Cavitation_Torque">Impeller Cavitation / Power Overload</option>
              <option value="Thermal_Overload">Motor Overheat (Stator → Coupling)</option>
            </select>
          </div>
          <div>
            <label style={labelStyle}>Duty Class</label>
            <select value={machineType} onChange={(e) => setMachineType(e.target.value)} style={selectStyle}>
              <option value="L">L (Light)</option>
              <option value="M">M (Med)</option>
              <option value="H">H (Heavy)</option>
            </select>
          </div>
        </div>

        <div>
          <label style={labelStyle}>What-If RPM: <b>{rpm} RPM</b></label>
          <input type="range" min="1150" max="2400" step="10" value={rpm} onChange={(e) => setRpm(Number(e.target.value))} style={{ width: '100%' }} />
        </div>

        <div>
          <label style={labelStyle}>What-If Load Torque: <b>{torque} Nm</b></label>
          <input type="range" min="15" max="75" step="1" value={torque} onChange={(e) => setTorque(Number(e.target.value))} style={{ width: '100%' }} />
        </div>

        <div>
          <label style={labelStyle}>Cooling Temp Delta (ΔT): <b>{tempDelta} K</b></label>
          <input
            type="range"
            min="6.5"
            max="12.5"
            step="0.1"
            value={tempDelta}
            onChange={(e) => setProcessTempK(Number((airTempK + Number(e.target.value)).toFixed(1)))}
            style={{ width: '100%' }}
          />
        </div>

        <div>
          <label style={labelStyle}>Bearing / Component Wear: <b>{toolWear} min</b></label>
          <input type="range" min="0" max="250" step="2" value={toolWear} onChange={(e) => setToolWear(Number(e.target.value))} style={{ width: '100%' }} />
        </div>

        <div style={{ fontSize: 12, background: 'rgba(30,41,59,0.85)', padding: 10, borderRadius: 8, lineHeight: 1.55 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>Power: <b>{powerKw} kW</b></span>
            <span>Eff: <b>{hydraulicEffPct}%</b></span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>Flow: <b>{flowM3h} m³/h</b></span>
            <span>Head: <b>{headM} m</b></span>
          </div>
          <div>
            NPSH Margin:{' '}
            <b style={{ color: npshMarginM < 1.0 ? '#f87171' : '#4ade80' }}>
              {npshMarginM} m {npshMarginM < 1.0 ? '(Cavitation Risk)' : '(Nominal)'}
            </b>
          </div>
          <div>
            ISO 10816 Vib:{' '}
            <b style={{ color: vibrationMmS > 4.5 ? '#f87171' : vibrationMmS > 1.8 ? '#fbbf24' : '#4ade80' }}>
              {vibrationMmS} mm/s • {isoZone}
            </b>
          </div>
          <div>Status: <b style={{ color: isSafe ? '#4ade80' : '#fbbf24' }}>{isSafe ? 'Safe Operating Envelope' : 'Derating Recommended'}</b></div>
          <div>Inspected Node: <b style={{ color: '#38bdf8' }}>{PART_LABELS[selectedPart] || selectedPart}</b></div>
        </div>

        <div style={{ display: 'flex', gap: 8 }}>
          <button
            onClick={optimizeSetpoint}
            disabled={!apiOnline || optimizing}
            style={{
              ...btnStyle('#0284c7', true),
              opacity: !apiOnline || optimizing ? 0.55 : 1,
            }}
          >
            {optimizing ? 'Optimizing...' : 'Auto-Optimize Setpoint'}
          </button>
          <button onClick={exportWorkOrder} style={btnStyle('#059669', true)}>
            Export Work Order
          </button>
        </div>
        {optMessage && (
          <div style={{ fontSize: 11, color: '#38bdf8', background: 'rgba(2,132,199,0.14)', padding: '6px 8px', borderRadius: 6, border: '1px solid rgba(56,189,248,0.3)' }}>
            {optMessage}
          </div>
        )}
        {woStatus && <div style={{ fontSize: 11, color: '#4ade80', textAlign: 'center' }}>{woStatus}</div>}
        {workOrders.length > 0 && (
          <div style={{ fontSize: 11, color: '#94a3b8', display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderTop: '1px solid rgba(148,163,184,0.18)', paddingTop: 6 }}>
            <span>SQLite Audit Log: <b style={{ color: '#e2e8f0' }}>{workOrders.length}</b></span>
            <button
              onClick={() => setShowWoDrawer((v) => !v)}
              style={{ background: 'transparent', border: '1px solid rgba(56,189,248,0.4)', color: '#38bdf8', borderRadius: 6, padding: '2px 8px', fontSize: 11, cursor: 'pointer' }}
            >
              {showWoDrawer ? 'Close Log' : 'View History'}
            </button>
          </div>
        )}
      </div>

      {/* Work-Order Audit History Drawer */}
      {showWoDrawer && (
        <div style={{ position: 'absolute', top: 16, right: 344, width: 320, maxHeight: '78vh', overflowY: 'auto', zIndex: 20, color: '#e2e8f0', background: 'rgba(15, 23, 42, 0.96)', backdropFilter: 'blur(12px)', padding: 14, borderRadius: 12, border: '1px solid rgba(56,189,248,0.35)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <b style={{ fontSize: 13, color: '#38bdf8' }}>SQLITE WORK-ORDER AUDIT LOG</b>
            <button onClick={() => setShowWoDrawer(false)} style={{ background: 'none', border: 'none', color: '#94a3b8', cursor: 'pointer', fontSize: 14 }}>✕</button>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {workOrders.map((wo) => (
              <div key={wo.id} style={{ background: 'rgba(30,41,59,0.9)', padding: 10, borderRadius: 8, fontSize: 11, border: '1px solid rgba(148,163,184,0.2)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 700 }}>
                  <span style={{ color: '#f8fafc' }}>{wo.id}</span>
                  <span style={{ color: wo.risk_pct >= 60 ? '#f87171' : wo.risk_pct > 35 ? '#fbbf24' : '#4ade80' }}>
                    {wo.fault_mode.replace(/_/g, ' ')} ({wo.risk_pct}%)
                  </span>
                </div>
                <div style={{ color: '#94a3b8', marginTop: 3 }}>
                  RUL: {wo.rul_hours}h • {new Date(wo.timestamp_utc).toLocaleTimeString()}
                </div>
                <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
                  {wo.payload && (
                    <button
                      onClick={() => downloadJson(`${wo.id}_${wo.fault_mode}.json`, wo.payload)}
                      style={{ background: '#0f766e', color: '#fff', border: 'none', borderRadius: 5, padding: '3px 8px', fontSize: 10, cursor: 'pointer' }}
                    >
                      Re-download JSON
                    </button>
                  )}
                  <button
                    onClick={() => deleteWorkOrder(wo.id)}
                    style={{ background: '#7f1d1d', color: '#fecaca', border: 'none', borderRadius: 5, padding: '3px 8px', fontSize: 10, cursor: 'pointer' }}
                  >
                    Delete
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 3D WebXR Canvas */}
      <Canvas shadows gl={{ alpha: true }} camera={{ position: [1.6, 1.15, 1.8], fov: 42 }}>
        <XR store={xrStore}>
          <SceneBackdrop />
          <ambientLight intensity={0.45} />
          <directionalLight position={[4, 6, 4]} intensity={1.8} castShadow />
          <directionalLight position={[-4, 3, -3]} intensity={0.7} color="#38bdf8" />
          <Environment preset="warehouse" />

          <Suspense fallback={null}>
            <PumpTwin
              showXrControls={showXrControls}
              rpm={rpm}
              torque={torque}
              powerKw={powerKw}
              riskPct={riskPct}
              rulHours={rulHours}
              npshMarginM={npshMarginM}
              vibrationMmS={vibrationMmS}
              exploded={exploded}
              xray={xray}
              liveStream={liveStream}
              presetKey={presetKey}
              faultMode={faultMode}
              twinScale={twinScale}
              twinYaw={twinYaw}
              selectedPart={selectedPart}
              selectedPartLabel={PART_LABELS[selectedPart] || selectedPart}
              onSelectPart={setSelectedPart}
              onToggleExplode={() => setExploded((v) => !v)}
              onToggleXray={() => setXray((v) => !v)}
              onToggleLive={() => setLiveStream((v) => !v)}
              onCyclePreset={cyclePreset}
              onAdjustRpm={(d) => setRpm((v) => Math.min(2400, Math.max(1150, v + d)))}
              onAdjustTorque={(d) => setTorque((v) => Math.min(75, Math.max(15, v + d)))}
              onCycleScale={cycleScale}
              onRotateYaw={(delta) => setTwinYaw((y) => y + delta)}
              onResetTransform={resetTransform}
              onOptimize={optimizeSetpoint}
              onExportWorkOrder={exportWorkOrder}
              apiOnline={apiOnline}
            />
          </Suspense>

          <OrbitControls makeDefault enableDamping target={[0, 0.35, 0]} />
        </XR>
      </Canvas>
    </div>
  )
}

const btnStyle = (bg, flex = false) => ({
  background: bg,
  color: '#fff',
  border: 'none',
  borderRadius: 8,
  padding: '8px 12px',
  fontSize: 12,
  fontWeight: 600,
  cursor: 'pointer',
  flex: flex ? 1 : undefined,
})

const labelStyle = { display: 'block', fontSize: 12, color: '#cbd5e1', marginBottom: 3 }
const selectStyle = { width: '100%', padding: '7px 8px', borderRadius: 8, background: '#1e293b', color: '#f8fafc', border: '1px solid #475569', fontSize: 12 }