import { Suspense, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { ContactShadows, Environment, Grid, OrbitControls } from '@react-three/drei'
import { createXRStore, XR } from '@react-three/xr'
import PumpTwin from './components/PumpTwin'

const xrStore = createXRStore()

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

const CASCADE_INFO = {
  Healthy: {
    root: 'None — Nominal Operating Envelope',
    secondary: 'All subsystems within ISO 10816 vibration & thermal thresholds.',
    action: 'Maintain standard condition-monitoring schedule.',
  },
  Bearing_Wear: {
    root: 'SKF 6207 Ball Bearings (Red)',
    secondary: 'Mechanical Seal Chamber & Packing Set (Amber) — 69% of pump failures surface at the seal due to bearing radial play.',
    action: 'Derate RPM <= 1350 & Torque <= 35 Nm; schedule bearing replacement.',
  },
  Cavitation_Torque: {
    root: 'Pump Impeller & Wear Rings (Red)',
    secondary: 'Mechanical Seal Chamber & Volute Casing (Amber) — pressure shockwaves accelerate seal face fracture.',
    action: 'Reduce RPM to restore NPSH margin; inspect suction strainer.',
  },
  Thermal_Overload: {
    root: '3-Phase Motor Stator (Red)',
    secondary: 'Drive Coupling & Drive-End Bearing (Amber) — thermal shaft growth induces coupling misalignment.',
    action: 'Reduce load torque <= 32 Nm and verify cooling airflow.',
  },
}

export default function App() {
  const [exploded, setExploded] = useState(false)
  const [xray, setXray] = useState(false)
  const [rpm, setRpm] = useState(1500)
  const [torque, setTorque] = useState(40)
  const [faultMode, setFaultMode] = useState('Healthy')
  const [selectedPart, setSelectedPart] = useState('Pump Impaller:1')

  // Local physics proxy until FastAPI WebSocket streaming is wired in Step 3
  const powerKw = Number(((torque * rpm * 2 * Math.PI) / 60000).toFixed(2))
  const baseRisk = faultMode === 'Healthy' ? 8 : 74
  const riskPct = Math.min(
    98,
    Math.max(5, Math.round(baseRisk + (torque - 40) * 1.35 + (rpm - 1500) * 0.04))
  )
  const rulHours = Math.max(4, Math.round((100 - riskPct) * 3.6))
  const isSafe = riskPct <= 35
  const diag = CASCADE_INFO[faultMode]

  const exportWorkOrder = () => {
    const payload = {
      work_order_id: `WO-${Date.now().toString().slice(-6)}`,
      timestamp_utc: new Date().toISOString(),
      asset: 'Centrifugal Pump Skid (PUMP-SKID-01)',
      fault_mode: faultMode,
      root_cause_component: diag.root,
      secondary_cascade_risk: diag.secondary,
      simulated_setpoint: { rpm, torque_nm: torque, power_kw: powerKw },
      predicted_failure_risk_pct: riskPct,
      estimated_rul_hours: rulHours,
      prescriptive_action: diag.action,
      selected_inspection_node: selectedPart,
      audit_note: 'Generated via TwinPulse XR What-If Sandbox (pre-execution verification).',
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${payload.work_order_id}_${faultMode}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div style={{ width: '100vw', height: '100vh', background: '#0b101b', position: 'relative', overflow: 'hidden', fontFamily: 'Inter, system-ui, sans-serif' }}>
      {/* Top-Left Brand & WebXR Launchers */}
      <div style={{ position: 'absolute', top: 16, left: 16, zIndex: 10, color: '#f1f5f9', background: 'rgba(15, 23, 42, 0.84)', backdropFilter: 'blur(10px)', padding: '12px 16px', borderRadius: 12, border: '1px solid rgba(56,189,248,0.28)' }}>
        <div style={{ fontSize: 18, fontWeight: 700, letterSpacing: 0.4 }}>
          TwinPulse <span style={{ color: '#38bdf8' }}>XR</span>
        </div>
        <div style={{ fontSize: 12, color: '#94a3b8', marginTop: 2 }}>
          IND-02 • Predictive Digital Twin & Process Sandbox
        </div>
        <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
          <button onClick={() => xrStore.enterVR()} style={btnStyle('#0284c7')}>Enter VR</button>
          <button onClick={() => xrStore.enterAR()} style={btnStyle('#0f766e')}>Enter AR</button>
        </div>
      </div>

      {/* Bottom-Left Root-Cause Cascade Card */}
      <div style={{ position: 'absolute', bottom: 16, left: 16, width: 390, zIndex: 10, color: '#e2e8f0', background: 'rgba(15, 23, 42, 0.88)', backdropFilter: 'blur(10px)', padding: 14, borderRadius: 12, border: `1px solid ${faultMode === 'Healthy' ? 'rgba(34,197,94,0.35)' : 'rgba(239,68,68,0.5)'}`, fontSize: 12, lineHeight: 1.5 }}>
        <div style={{ fontWeight: 700, color: faultMode === 'Healthy' ? '#4ade80' : '#f87171', marginBottom: 6 }}>
          ROOT-CAUSE & CASCADE DIAGNOSTICS
        </div>
        <div><b style={{ color: '#fca5a5' }}>Root Cause:</b> {diag.root}</div>
        <div style={{ marginTop: 4 }}><b style={{ color: '#fcd34d' }}>Cascade Risk:</b> {diag.secondary}</div>
        <div style={{ marginTop: 4 }}><b style={{ color: '#38bdf8' }}>Prescriptive Fix:</b> {diag.action}</div>
      </div>

      {/* Right Spatial Inspection & What-If Sandbox */}
      <div style={{ position: 'absolute', top: 16, right: 16, width: 305, zIndex: 10, color: '#e2e8f0', background: 'rgba(15, 23, 42, 0.88)', backdropFilter: 'blur(10px)', padding: 16, borderRadius: 12, border: '1px solid rgba(148,163,184,0.25)', display: 'flex', flexDirection: 'column', gap: 11 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span style={{ fontSize: 13, fontWeight: 700, color: '#38bdf8' }}>WHAT-IF SANDBOX</span>
          <span style={{ fontSize: 11, padding: '2px 8px', borderRadius: 99, background: riskPct > 60 ? '#dc2626' : riskPct > 35 ? '#d97706' : '#16a34a', fontWeight: 700 }}>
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
          <label style={labelStyle}>Fault Scenario (Root + Cascade)</label>
          <select value={faultMode} onChange={(e) => setFaultMode(e.target.value)} style={selectStyle}>
            <option value="Healthy">Healthy Baseline</option>
            <option value="Bearing_Wear">Bearing Wear (SKF 6207 → Seal)</option>
            <option value="Cavitation_Torque">Impeller Cavitation (Impeller → Seal)</option>
            <option value="Thermal_Overload">Motor Overheat (Stator → Coupling)</option>
          </select>
        </div>

        <div>
          <label style={labelStyle}>What-If RPM: <b>{rpm} RPM</b></label>
          <input type="range" min="1100" max="2400" step="20" value={rpm} onChange={(e) => setRpm(Number(e.target.value))} style={{ width: '100%' }} />
        </div>

        <div>
          <label style={labelStyle}>What-If Load Torque: <b>{torque} Nm</b></label>
          <input type="range" min="15" max="75" step="1" value={torque} onChange={(e) => setTorque(Number(e.target.value))} style={{ width: '100%' }} />
        </div>

        <div style={{ fontSize: 12, background: 'rgba(30,41,59,0.85)', padding: 10, borderRadius: 8, lineHeight: 1.55 }}>
          <div>Mechanical Power: <b>{powerKw} kW</b></div>
          <div>Status: <b style={{ color: isSafe ? '#4ade80' : '#fbbf24' }}>{isSafe ? 'Safe Operating Envelope' : 'Derating Recommended'}</b></div>
          <div>Inspected Node: <b style={{ color: '#38bdf8' }}>{PART_LABELS[selectedPart] || selectedPart}</b></div>
        </div>

        <button onClick={exportWorkOrder} style={btnStyle('#059669')}>
          Export Auditable Work Order (.json)
        </button>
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

const labelStyle = { display: 'block', fontSize: 12, color: '#cbd5e1', marginBottom: 4 }
const selectStyle = { width: '100%', padding: '7px 8px', borderRadius: 8, background: '#1e293b', color: '#f8fafc', border: '1px solid #475569', fontSize: 12 }