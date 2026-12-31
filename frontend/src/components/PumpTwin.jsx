import { useEffect, useMemo, useRef, useState } from 'react'
import { useXR } from '@react-three/xr'
import { useFrame } from '@react-three/fiber'
import { Line, Text, useGLTF } from '@react-three/drei'
import * as THREE from 'three'

// Normalize node names so Three.js GLTFLoader sanitization (spaces/colons -> _) never breaks matching
const norm = (s = '') => s.toLowerCase().replace(/[^a-z0-9]/g, '')

const FAULT_CASCADE_MAP = {
    Bearing_Wear: {
        primary: ['DIN 625 SKF SKF 6207:1', 'DIN 625 SKF SKF 6207:2'],
        secondary: [
            'Seal Chamber:1',
            'Pump Packing Set:1',
            'Pump Packing Set:2',
            'Pump Packing Set:3',
            'Pump Packing Set:4',
            'House Bearing:1',
        ],
    },
    Cavitation_Torque: {
        primary: ['Pump Impaller:1', 'Wear Ring:1', 'Wear Ring:2'],
        secondary: ['Seal Chamber:1', 'Casing pump:1'],
    },
    Thermal_Overload: {
        primary: ['4722352:1'],
        secondary: ['Coupling:1', 'DIN 625 SKF SKF 6207:1'],
    },
    General_Anomaly: {
        primary: ['Shaft:1', 'Coupling:1'],
        secondary: ['Seal Chamber:1', 'DIN 625 SKF SKF 6207:1'],
    },
}

// Local-space offsets (CAD Z-up coordinates) for smooth Exploded X-Ray view
const EXPLODE_OFFSETS = {
    'Pump Protection:1': [0, 0, 0.24],   // Lift yellow guard upward (+Z)
    'Casing pump:1': [0, -0.22, 0],      // Slide blue volute outward (-Y) to expose orange impeller
    '4722352:1': [0, 0.16, 0],           // Slide motor outward (+Y)
    'Coupling:1': [0, 0.05, 0],          // Slight separation on coupling
}
const EXPLODE_ENTRIES = Object.entries(EXPLODE_OFFSETS)
const ROTATING_PARTS = ['Pump Impaller:1', 'Shaft:1']
const CALLOUT_POINTS = [[0, 0, 0], [0, 0.26, 0.14]]
const FLOW_COUNT = 28
const BTN_GEO_FULL = new THREE.BoxGeometry(0.35, 0.068, 0.022)
const BTN_GEO_HALF = new THREE.BoxGeometry(0.165, 0.068, 0.022)
const CALLOUT_LABELS = {
    Bearing_Wear: 'ROOT: SKF 6207 BEARING',
    Cavitation_Torque: 'ROOT: IMPELLER CAVITATION',
    Thermal_Overload: 'ROOT: 3-PHASE STATOR',
    General_Anomaly: 'ROOT: SHAFT / COUPLING',
}

function XRButton3D({ position, label, color, onClick, disabled = false, half = false }) {
    const [hovered, setHovered] = useState(false)
    const [pressed, setPressed] = useState(false)

    return (
        <group
            position={[position[0], position[1], position[2] + (pressed ? -0.005 : 0)]}
            scale={hovered && !disabled ? 1.04 : 1}
        >
            <mesh
                geometry={half ? BTN_GEO_HALF : BTN_GEO_FULL}
                onClick={(e) => {
                    e.stopPropagation()
                    if (!disabled) onClick?.()
                }}
                onPointerDown={(e) => {
                    e.stopPropagation()
                    if (!disabled) setPressed(true)
                }}
                onPointerUp={(e) => {
                    e.stopPropagation()
                    setPressed(false)
                }}
                onPointerOver={(e) => {
                    e.stopPropagation()
                    if (!disabled) {
                        setHovered(true)
                        document.body.style.cursor = 'pointer'
                    }
                }}
                onPointerOut={() => {
                    setHovered(false)
                    setPressed(false)
                    document.body.style.cursor = 'auto'
                }}
            >
                <meshStandardMaterial
                    color={disabled ? '#334155' : color}
                    emissive={hovered && !disabled ? '#38bdf8' : '#000000'}
                    emissiveIntensity={hovered && !disabled ? 0.35 : 0}
                    roughness={0.35}
                    metalness={0.15}
                />
            </mesh>
            <Text
                position={[0, 0, 0.014]}
                fontSize={0.023}
                color={disabled ? '#94a3b8' : '#ffffff'}
                anchorX="center"
                anchorY="middle"
            >
                {label}
            </Text>
        </group>
    )
}

const TRACKED_NAMES = [
    ...Object.keys(EXPLODE_OFFSETS),
    'Pump Impaller:1',
    'Shaft:1',
    'DIN 625 SKF SKF 6207:1',
    'DIN 625 SKF SKF 6207:2',
    'House Bearing:1',
    'Seal Chamber:1',
    'Pump Packing Set:1',
    'Pump Packing Set:2',
    'Pump Packing Set:3',
    'Pump Packing Set:4',
    'Wear Ring:1',
    'Wear Ring:2',
    'Base Pump:1',
]

// Lookup map: normalized Three.js name -> canonical name used by App.jsx
const CANONICAL_BY_NORM = Object.fromEntries(TRACKED_NAMES.map((n) => [norm(n), n]))
const XRAY_SHELLS = new Set(['Casing pump:1', 'House Bearing:1'])

export default function PumpTwin({
    rpm = 1500,
    torque = 38,
    powerKw = 6.17,
    riskPct = 0,
    rulHours = 300,
    npshMarginM = 3.3,
    vibrationMmS = 1.4,
    exploded = false,
    xray = false,
    liveStream = false,
    presetKey = 'Healthy',
    faultMode = 'Healthy',
    twinScale = 1,
    twinYaw = 0,
    showXrControls = false,
    selectedPart,
    selectedPartLabel,
    onSelectPart,
    onToggleExplode,
    onToggleXray,
    onToggleLive,
    onCyclePreset,
    onAdjustRpm,
    onAdjustTorque,
    onCycleScale,
    onRotateYaw,
    onResetTransform,
    onOptimize,
    onExportWorkOrder,
    apiOnline = false,
}) {
    const { scene } = useGLTF('/models/pump.glb')
    const twinScene = useMemo(() => scene.clone(true), [scene])

    const basePositions = useRef({})
    const nodeRefs = useRef({})
    const primaryMeshes = useRef([])
    const jitterGroup = useRef()
    const assemblyRef = useRef()
    const calloutGroupRef = useRef()
    const flowInstRef = useRef()
    const tmpWorldPos = useMemo(() => new THREE.Vector3(), [])
    const flowDummy = useMemo(() => new THREE.Object3D(), [])

    // 1. Clone materials per mesh and bind sanitized Three.js nodes to canonical names
    useEffect(() => {
        nodeRefs.current = {}
        basePositions.current = {}

        twinScene.traverse((obj) => {
            const canonical = CANONICAL_BY_NORM[norm(obj.name)]
            if (canonical && !nodeRefs.current[canonical]) {
                nodeRefs.current[canonical] = obj
                basePositions.current[canonical] = obj.position.clone()
            }
            if (obj.isMesh && obj.material) {
                obj.material = obj.material.clone()
                obj.material.side = THREE.FrontSide
                obj.userData.origOpacity = obj.material.opacity ?? 1
                obj.userData.origTransparent = obj.material.transparent ?? false
            }
        })
    }, [twinScene])

    // 2. Apply X-Ray transparency + Red Primary / Amber Secondary cascade highlights
    useEffect(() => {
        const cascade = FAULT_CASCADE_MAP[faultMode] || { primary: [], secondary: [] }
        const primarySet = new Set(cascade.primary)
        const secondarySet = new Set(cascade.secondary)
        primaryMeshes.current = []

        const applyToNode = (groupName, fn) => {
            const grp = nodeRefs.current[groupName]
            if (!grp) return
            grp.traverse((child) => {
                if (child.isMesh && child.material) fn(child.material, child)
            })
        }

        // Reset all meshes to clean baseline
        twinScene.traverse((obj) => {
            if (obj.isMesh && obj.material) {
                obj.material.emissive?.setHex(0x000000)
                obj.material.emissiveIntensity = 0
                obj.material.transparent = obj.userData.origTransparent
                obj.material.opacity = obj.userData.origOpacity
                obj.material.depthWrite = true
            }
        })

        // Secondary Cascade Risk (Amber)
        secondarySet.forEach((name) => {
            applyToNode(name, (mat) => {
                mat.emissive?.setHex(0xf59e0b)
                mat.emissiveIntensity = 0.7
            })
        })

        // Root-Cause Primary Fault (Red — pulsed in useFrame)
        primarySet.forEach((name) => {
            applyToNode(name, (mat, mesh) => {
                mat.emissive?.setHex(faultMode === 'Thermal_Overload' ? 0xff3b00 : 0xff1744)
                mat.emissiveIntensity = 1.2
                primaryMeshes.current.push(mesh)
            })
        })

        // Translucent X-Ray glass on outer volute & bearing housing
        if (xray) {
            XRAY_SHELLS.forEach((name) => {
                applyToNode(name, (mat) => {
                    mat.transparent = true
                    mat.opacity = 0.22
                    mat.depthWrite = false
                })
            })
        }

        // Cyan highlight on user-clicked component if not currently faulting
        if (selectedPart && !primarySet.has(selectedPart) && !secondarySet.has(selectedPart)) {
            applyToNode(selectedPart, (mat) => {
                mat.emissive?.setHex(0x00d4ff)
                mat.emissiveIntensity = 0.45
            })
        }
    }, [twinScene, xray, faultMode, selectedPart])

    // 3. Per-frame animation: RPM spin, frame-rate-independent exploded lerp, root-cause pulse & vibration
    useFrame((state, delta) => {
        const t = state.clock.elapsedTime
        const dt = Math.min(delta, 0.05)

        // Spin impeller & shaft proportionally to live RPM (scaled to avoid stroboscopic aliasing)
        const radPerSec = (rpm / 60) * 0.45
        for (let i = 0; i < ROTATING_PARTS.length; i++) {
            const node = nodeRefs.current[ROTATING_PARTS[i]]
            if (node) node.rotation.y += radPerSec * dt
        }

        // Frame-rate-independent Exploded View damping (consistent across 60Hz desktop & 90/120Hz XR)
        const dampAlpha = 1 - Math.exp(-8 * dt)
        for (let i = 0; i < EXPLODE_ENTRIES.length; i++) {
            const [name, offset] = EXPLODE_ENTRIES[i]
            const node = nodeRefs.current[name]
            const base = basePositions.current[name]
            if (!node || !base) continue
            node.position.x = THREE.MathUtils.lerp(node.position.x, base.x + (exploded ? offset[0] : 0), dampAlpha)
            node.position.y = THREE.MathUtils.lerp(node.position.y, base.y + (exploded ? offset[1] : 0), dampAlpha)
            node.position.z = THREE.MathUtils.lerp(node.position.z, base.z + (exploded ? offset[2] : 0), dampAlpha)
        }

        // Pulse primary fault emissive intensity
        const primaries = primaryMeshes.current
        if (primaries.length > 0) {
            const pulse = 0.75 + Math.sin(t * 6) * 0.45
            for (let i = 0; i < primaries.length; i++) {
                primaries[i].material.emissiveIntensity = pulse
            }
        }

        // Smoothly damp assembly scale & yaw rotation for VR/AR inspection
        if (assemblyRef.current) {
            const curScale = assemblyRef.current.scale.x
            const nextScale = THREE.MathUtils.lerp(curScale, twinScale, dampAlpha)
            assemblyRef.current.scale.setScalar(nextScale)
            assemblyRef.current.rotation.y = THREE.MathUtils.lerp(assemblyRef.current.rotation.y, twinYaw, dampAlpha)
        }

        // Subtle mechanical jitter under active Bearing/Cavitation fault
        if (jitterGroup.current) {
            const vib = faultMode === 'Healthy' ? 0 : faultMode === 'Bearing_Wear' ? 0.004 : 0.0025
            jitterGroup.current.position.x = Math.sin(t * 55) * vib
            jitterGroup.current.position.z = Math.cos(t * 62) * vib
        }

        // Keep 3D callout leader line anchored to the active primary fault node
        if (calloutGroupRef.current && faultMode !== 'Healthy') {
            const primaryName = FAULT_CASCADE_MAP[faultMode]?.primary?.[0]
            const targetNode = primaryName ? nodeRefs.current[primaryName] : null
            if (targetNode) {
                targetNode.getWorldPosition(tmpWorldPos)
                calloutGroupRef.current.position.copy(tmpWorldPos)
            }
        }

        // Zero-allocation InstancedMesh fluid/cavitation particle ring around impeller
        if (flowInstRef.current) {
            const cavitating = faultMode === 'Cavitation_Torque' || npshMarginM < 1.0
            const speed = (rpm / 1550) * 3.2
            for (let i = 0; i < FLOW_COUNT; i++) {
                const angle = (i / FLOW_COUNT) * Math.PI * 2 + t * speed
                const jitterR = cavitating ? Math.sin(t * 18 + i * 2.1) * 0.032 : 0
                const r = 0.16 + jitterR
                const x = -0.26 + Math.sin(t * 2.4 + i) * (cavitating ? 0.03 : 0.01)
                const y = 0.34 + Math.cos(angle) * r
                const z = Math.sin(angle) * r
                flowDummy.position.set(x, y, z)
                const s = cavitating ? 0.011 + Math.abs(Math.sin(t * 14 + i)) * 0.008 : 0.008
                flowDummy.scale.setScalar(s)
                flowDummy.updateMatrix()
                flowInstRef.current.setMatrixAt(i, flowDummy.matrix)
            }
            flowInstRef.current.instanceMatrix.needsUpdate = true
        }
    })

    // Walk up from clicked "Solid1_*" mesh to its tracked canonical CAD parent
    const handlePointerClick = (e) => {
        e.stopPropagation()
        let cur = e.object
        while (cur) {
            const canonical = CANONICAL_BY_NORM[norm(cur.name)]
            if (canonical) {
                onSelectPart?.(canonical)
                return
            }
            cur = cur.parent
        }
    }

    const inXrSession = useXR((s) => s.mode === 'immersive-vr' || s.mode === 'immersive-ar')
    const showControlPanel = inXrSession || showXrControls
    const statusColor = faultMode === 'Healthy' ? '#4ade80' : riskPct >= 60 ? '#f87171' : '#fbbf24'
    const cavitating = faultMode === 'Cavitation_Torque' || npshMarginM < 1.0

    return (
        <group>
            {/* Diegetic 3D spatial HUD visible inside VR/AR headsets as well as desktop */}
            <group position={[0, 1.32, 0]}>
                <mesh position={[0, selectedPartLabel ? -0.05 : -0.03, -0.012]}>
                    <planeGeometry args={[1.38, selectedPartLabel ? 0.21 : 0.15]} />
                    <meshBasicMaterial color="#0b101b" transparent opacity={0.78} side={THREE.DoubleSide} depthWrite={false} />
                </mesh>
                <Text
                    fontSize={0.052}
                    color={statusColor}
                    anchorX="center"
                    anchorY="middle"
                    outlineWidth={0.004}
                    outlineColor="#0b101b"
                >
                    {`${faultMode.replace(/_/g, ' ').toUpperCase()}  •  RISK ${riskPct}%  •  RUL ${rulHours}h`}
                </Text>
                <Text
                    position={[0, -0.062, 0]}
                    fontSize={0.034}
                    color="#cbd5e1"
                    anchorX="center"
                    anchorY="middle"
                    outlineWidth={0.003}
                    outlineColor="#0b101b"
                >
                    {`${rpm} RPM  |  ${powerKw} kW  |  VIB ${vibrationMmS} mm/s`}
                </Text>
                {selectedPartLabel && (
                    <Text
                        position={[0, -0.112, 0]}
                        fontSize={0.026}
                        color="#38bdf8"
                        anchorX="center"
                        anchorY="middle"
                        outlineWidth={0.003}
                        outlineColor="#0b101b"
                    >
                        {`NODE: ${selectedPartLabel}`}
                    </Text>
                )}
            </group>

            {/* Diegetic 3D XR Control Panel for VR/AR hands & controllers */}
            {showControlPanel && (
            <group position={[-0.96, 0.56, 0.24]} rotation={[0, 0.42, 0]}>
                <mesh position={[0, -0.075, -0.015]}>
                    <boxGeometry args={[0.42, 0.96, 0.015]} />
                    <meshStandardMaterial color="#0f172a" transparent opacity={0.86} roughness={0.6} />
                </mesh>
                <Text position={[0, 0.365, 0.005]} fontSize={0.024} color="#38bdf8" anchorX="center" anchorY="middle">
                    XR CONTROLS
                </Text>
                <XRButton3D
                    position={[0, 0.29, 0.005]}
                    label={exploded ? 'ASSEMBLE' : 'EXPLODE VIEW'}
                    color={exploded ? '#2563eb' : '#1e293b'}
                    onClick={onToggleExplode}
                />
                <XRButton3D
                    position={[0, 0.21, 0.005]}
                    label={xray ? 'SOLID CASING' : 'X-RAY CASING'}
                    color={xray ? '#7c3aed' : '#1e293b'}
                    onClick={onToggleXray}
                />
                <XRButton3D
                    position={[0, 0.13, 0.005]}
                    label={liveStream ? '● LIVE PLANT' : 'WHAT-IF MODE'}
                    color={liveStream ? '#dc2626' : '#1e293b'}
                    onClick={onToggleLive}
                />
                <XRButton3D
                    position={[0, 0.05, 0.005]}
                    label={`PRESET: ${presetKey.replace(/_/g, ' ')}`}
                    color="#0f766e"
                    disabled={liveStream}
                    onClick={onCyclePreset}
                />
                <XRButton3D
                    position={[-0.09, -0.03, 0.005]}
                    half
                    label="RPM -"
                    color="#334155"
                    disabled={liveStream}
                    onClick={() => onAdjustRpm?.(-50)}
                />
                <XRButton3D
                    position={[0.09, -0.03, 0.005]}
                    half
                    label="RPM +"
                    color="#334155"
                    disabled={liveStream}
                    onClick={() => onAdjustRpm?.(50)}
                />
                <XRButton3D
                    position={[-0.09, -0.11, 0.005]}
                    half
                    label={`TQ - (${torque})`}
                    color="#334155"
                    disabled={liveStream}
                    onClick={() => onAdjustTorque?.(-2)}
                />
                <XRButton3D
                    position={[0.09, -0.11, 0.005]}
                    half
                    label="TQ +"
                    color="#334155"
                    disabled={liveStream}
                    onClick={() => onAdjustTorque?.(2)}
                />
                <XRButton3D
                    position={[-0.09, -0.19, 0.005]}
                    half
                    label="ROT -45°"
                    color="#1e293b"
                    onClick={() => onRotateYaw?.(-Math.PI / 4)}
                />
                <XRButton3D
                    position={[0.09, -0.19, 0.005]}
                    half
                    label="ROT +45°"
                    color="#1e293b"
                    onClick={() => onRotateYaw?.(Math.PI / 4)}
                />
                <XRButton3D
                    position={[-0.09, -0.27, 0.005]}
                    half
                    label={`SCALE ${twinScale}x`}
                    color="#1e293b"
                    onClick={onCycleScale}
                />
                <XRButton3D
                    position={[0.09, -0.27, 0.005]}
                    half
                    label="RECENTER"
                    color="#1e293b"
                    onClick={onResetTransform}
                />
                <XRButton3D
                    position={[0, -0.35, 0.005]}
                    label="AUTO-OPTIMIZE"
                    color="#0284c7"
                    disabled={!apiOnline || liveStream}
                    onClick={onOptimize}
                />
                <XRButton3D
                    position={[0, -0.43, 0.005]}
                    label="EXPORT WO"
                    color="#059669"
                    onClick={onExportWorkOrder}
                />
            </group>
            )}

            <group ref={assemblyRef}>
                {/* Instanced laminar / cavitation flow ring */}
                <instancedMesh ref={flowInstRef} args={[null, null, FLOW_COUNT]}>
                    <sphereGeometry args={[1, 8, 8]} />
                    <meshBasicMaterial color={cavitating ? '#fb7185' : '#38bdf8'} transparent opacity={0.78} />
                </instancedMesh>

                {/* 3D Callout Leader Line pointing to primary faulting sub-assembly */}
                {faultMode !== 'Healthy' && (
                    <group ref={calloutGroupRef}>
                        <Line points={CALLOUT_POINTS} color="#f87171" lineWidth={2} />
                        <Text
                            position={[0, 0.295, 0.14]}
                            fontSize={0.032}
                            color="#fca5a5"
                            anchorX="center"
                            anchorY="bottom"
                            outlineWidth={0.003}
                            outlineColor="#0b101b"
                        >
                            {CALLOUT_LABELS[faultMode] || 'ROOT: ANOMALY'}
                        </Text>
                    </group>
                )}

                {/* AR / VR spatial placement anchor ring */}
                <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.035, 0]}>
                    <ringGeometry args={[0.72, 0.745, 64]} />
                    <meshBasicMaterial color={statusColor} transparent opacity={0.45} />
                </mesh>

                <group ref={jitterGroup}>
                    <primitive
                        object={twinScene}
                        rotation={[-Math.PI / 2, 0, 0]}
                        position={[0, 0.12, 0]}
                        scale={2.2}
                        onClick={handlePointerClick}
                        onPointerOver={(e) => {
                            e.stopPropagation()
                            document.body.style.cursor = 'pointer'
                        }}
                        onPointerOut={() => {
                            document.body.style.cursor = 'auto'
                        }}
                    />
                </group>
            </group>
        </group>
    )
}

useGLTF.preload('/models/pump.glb')