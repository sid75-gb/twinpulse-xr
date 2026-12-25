import { useEffect, useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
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
}

// Local-space offsets (CAD Z-up coordinates) for smooth Exploded X-Ray view
const EXPLODE_OFFSETS = {
    'Pump Protection:1': [0, 0, 0.24],   // Lift yellow guard upward (+Z)
    'Casing pump:1': [0, -0.22, 0],      // Slide blue volute outward (-Y) to expose orange impeller
    '4722352:1': [0, 0.16, 0],           // Slide motor outward (+Y)
    'Coupling:1': [0, 0.05, 0],          // Slight separation on coupling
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
    exploded = false,
    xray = false,
    faultMode = 'Healthy',
    selectedPart,
    onSelectPart,
}) {
    const { scene } = useGLTF('/models/pump.glb')
    const twinScene = useMemo(() => scene.clone(true), [scene])

    const basePositions = useRef({})
    const nodeRefs = useRef({})
    const primaryMeshes = useRef([])
    const jitterGroup = useRef()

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

    // 3. Per-frame animation: RPM spin, exploded lerp, root-cause pulse & vibration
    useFrame((state, delta) => {
        const t = state.clock.elapsedTime

        // Spin impeller & shaft proportionally to live RPM
        const radPerSec = (rpm / 60) * 0.45
            ;['Pump Impaller:1', 'Shaft:1'].forEach((name) => {
                const node = nodeRefs.current[name]
                if (node) node.rotation.y += radPerSec * delta
            })

        // Smooth Exploded View interpolation
        Object.entries(EXPLODE_OFFSETS).forEach(([name, offset]) => {
            const node = nodeRefs.current[name]
            const base = basePositions.current[name]
            if (!node || !base) return
            node.position.x = THREE.MathUtils.lerp(node.position.x, base.x + (exploded ? offset[0] : 0), 0.08)
            node.position.y = THREE.MathUtils.lerp(node.position.y, base.y + (exploded ? offset[1] : 0), 0.08)
            node.position.z = THREE.MathUtils.lerp(node.position.z, base.z + (exploded ? offset[2] : 0), 0.08)
        })

        // Pulse primary fault emissive intensity
        if (primaryMeshes.current.length > 0) {
            const pulse = 0.75 + Math.sin(t * 6) * 0.45
            for (const mesh of primaryMeshes.current) {
                mesh.material.emissiveIntensity = pulse
            }
        }

        // Subtle mechanical jitter under active Bearing/Cavitation fault
        if (jitterGroup.current) {
            const vib = faultMode === 'Healthy' ? 0 : faultMode === 'Bearing_Wear' ? 0.004 : 0.0025
            jitterGroup.current.position.x = Math.sin(t * 55) * vib
            jitterGroup.current.position.z = Math.cos(t * 62) * vib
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

    return (
        <group ref={jitterGroup}>
            <primitive
                object={twinScene}
                rotation={[-Math.PI / 2, 0, 0]}
                position={[0, 0.12, 0]}
                scale={2.2}
                onClick={handlePointerClick}
            />
        </group>
    )
}

useGLTF.preload('/models/pump.glb')