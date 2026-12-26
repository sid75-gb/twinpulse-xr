import { Suspense, useEffect, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { ContactShadows, Environment, Grid, OrbitControls } from '@react-three/drei'
import { createXRStore, XR } from '@react-three/xr'
import PumpTwin from './components/PumpTwin'

const xrStore = createXRStore()
const API_BASE = 'http://127.0.0.1:8000'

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
  Bearing_Wear: { machine_type: 'L', rpm: 1520, torque_nm: 43, air_temp_k: 298.8, process_temp_k: 309.5, tool_wear_min: 232 },
  Cavitation_Torque: { machine_type: 'M', rpm: 1950, torque_nm: 58, air_temp_k: 299.5, process_temp_k: 309.8, tool_wear_min: 120 },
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

  // Switch all telemetry sliders to a realistic AI4I 2020 fault envelope
  const applyPreset = (key) => {
    setPresetKey(key)
    const p = DEFAULT_PRESETS[key] || DEFAULT_PRESETS.Healthy
    setMachineType(p.machine_type)
    setRpm(p.rpm)
    setTorque(p.torque_nm)
    setAirTempK(p.air_temp_k)
    setProcessTempK(p.process_temp_k)
    setToolWear(p.tool_wear_min)
  }

  // Call live FastAPI two-stage ML inference whenever any What-If parameter changes
  useEffect(() => {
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
      } catch (err) {
        if (err.name !== 'AbortError') setApiOnline(false)
      }
    }, 80)

    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [machineType, rpm, torque, airTempK, processTempK, toolWear])

  const faultMode = prediction?.fault_mode ?? 'Healthy'
  const riskPct = prediction?.risk_pct ?? 0
  const rulHours = prediction?.rul_hours ?? 300
  const isSafe = prediction?.is_safe ?? true
  const powerKw = prediction?.derived_physics?.power_kw ?? Number(((torque * rpm * 2 * Math.PI) / 60000).toFixed(2))
  const tempDelta = Number((processTempK - airTempK).toFixed(1))
  const diag = prediction?.diagnostics ?? {
    root_component: 'Waiting for FastAPI ML Engine...',
    secondary_risk: 'Start uvicorn on port 8000 for live predictions.',
    prescriptive_action: 'Run: uvicorn backend.app.main:app --reload --port 8000',
    safe_target: '—',
  }
  const topDrivers = prediction?.top_drivers ?? []

  const exportWorkOrder = async () => {
    const woId = `WO-${Date.now().toString().slice(-6)}`
    const payload = {
      work_order_id: woId,
      timestamp_utc: new Date().toISOString(),
      asset: 'Centrifugal Pump Skid (PUMP-SKID-01)',
      ml_engine: 'TwinPulse Two-Stage RandomForest (ROC-AUC 0.9841)',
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
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${woId}_${faultMode}.json`
    a.click()
    URL.revokeObjectURL(url)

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
          IND-02 • Two-Stage Explainable Digital Twin (AUC 0.984)
        </div>
        <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
          <button onClick={() => xrStore.enterVR()} style={btnStyle('#0284c7')}>Enter VR</button>
          <button onClick={() => xrStore.enterAR()} style={btnStyle('#0f766e')}>Enter AR</button>
        </div>
      </div>

      {/* Bottom-Left Root-Cause Cascade + Explainable AI (XAI) Card */}
      <div style={{ position: 'absolute', bottom: 16, left: 16, width: 420, zIndex: 10, color: '#e2e8f0', background: 'rgba(15, 23, 42, 0.90)', backdropFilter: 'blur(10px)', padding: 14, borderRadius: 12, border: `1px solid ${faultMode === 'Healthy' ? 'rgba(34,197,94,0.4)' : 'rgba(239,68,68,0.55)'}`, fontSize: 12, lineHeight: 1.5 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
          <span style={{ fontWeight: 700, color: faultMode === 'Healthy' ? '#4ade80' : '#f87171' }}>
            DIAGNOSIS: {faultMode.replace('_', ' ').toUpperCase()}
          </span>
          <span style={{ fontSize: 11, color: '#94a3b8' }}>Safe Target: {diag.safe_target}</span>
        </div>

        <div><b style={{ color: '#fca5a5' }}>Root Cause:</b> {diag.root_component}</div>
        <div style={{ marginTop: 3 }}><b style={{ color: '#fcd34d' }}>Cascade Risk:</b> {diag.secondary_risk}</div>
        <div style={{ marginTop: 3 }}><b style={{ color: '#38bdf8' }}>Prescriptive Fix:</b> {diag.prescriptive_action}</div>

        {/* Explainable AI Drivers */}
        {topDrivers.length > 0 && (
          <div style={{ marginTop: 10, paddingTop: 8, borderTop: '1px solid rgba(148,163,184,0.2)' }}>
            <div style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', letterSpacing: 0.6, marginBottom: 5 }}>
              EXPLAINABLE AI — TOP TELEMETRY DRIVERS (VS. HEALTHY BASELINE)
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {topDrivers.map((d) => (
                <div key={d.feature} style={{ background: 'rgba(30,41,59,0.9)', padding: '4px 8px', borderRadius: 6, fontSize: 11, border: '1px solid rgba(56,189,248,0.2)' }}>
                  <span style={{ color: '#cbd5e1' }}>{d.feature.split(' [')[0]}: </span>
                  <b style={{ color: Math.abs(d.z_score) > 1.5 ? '#fb7185' : '#38bdf8' }}>
                    {d.z_score >= 0 ? `+${d.z_score}σ` : `${d.z_score}σ`}
                  </b>
                </div>
              ))}
            </div>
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

        <div>
          <label style={labelStyle}>Load Telemetry Scenario (Real ML Input)</label>
          <select value={presetKey} onChange={(e) => applyPreset(e.target.value)} style={selectStyle}>
            <option value="Healthy">Healthy Baseline</option>
            <option value="Bearing_Wear">Bearing Wear (SKF 6207 → Seal)</option>
            <option value="Cavitation_Torque">Impeller Cavitation / Power Overload</option>
            <option value="Thermal_Overload">Motor Overheat (Stator → Coupling)</option>
          </select>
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
          <div>Mechanical Power: <b>{powerKw} kW</b></div>
          <div>Status: <b style={{ color: isSafe ? '#4ade80' : '#fbbf24' }}>{isSafe ? 'Safe Operating Envelope' : 'Derating Recommended'}</b></div>
          <div>Inspected Node: <b style={{ color: '#38bdf8' }}>{PART_LABELS[selectedPart] || selectedPart}</b></div>
        </div>

        <button onClick={exportWorkOrder} style={btnStyle('#059669')}>
          Export Auditable Work Order (.json)
        </button>
        {woStatus && <div style={{ fontSize: 11, color: '#4ade80', textAlign: 'center' }}>{woStatus}</div>}
      </div>

      {/* 3D WebXR Canvas */}
      <Canvas shadows camera={{ position: [1.6, 1.15, 1.8], fov: 42 }}>
        <color attach="background" args={['#0b101b']} />
        <XR store={xrStore}>
          <ambientLight intensity={0.45} />
          <directionalLight position={[4, 6, 4]} intensity={1.8} castShadow />
          <directionalLight position={[-4, 3, -3]} intensity={0.7} color="#38bdf8" />
          <Environment preset="warehouse" />

          <Suspense fallback={null}>
            <PumpTwin
              rpm={rpm}
              exploded={exploded}
              xray={xray}
              faultMode={faultMode}
              selectedPart={selectedPart}
              onSelectPart={setSelectedPart}
            />
          </Suspense>

          <ContactShadows position={[0, -0.04, 0]} opacity={0.55} scale={6} blur={2} />
          <Grid infiniteGrid fadeDistance={10} sectionColor="#1e3a5f" cellColor="#111c33" position={[0, -0.05, 0]} />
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