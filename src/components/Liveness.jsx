import React, { useRef, useEffect, useState } from 'react'
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection'
import '@tensorflow/tfjs-backend-webgl'

// distance between two {x,y} points
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y)

// MediaPipe FaceMesh landmark indices used for EAR (these are standard indices)
const LEFT_EYE = [33, 160, 158, 133, 153, 144]
const RIGHT_EYE = [362, 385, 387, 263, 373, 380]

/**
 * eyeAspectRatio expects landmarks = array of objects {x,y,z,name}
 * indices = six indices for that eye (same as earlier scaffold)
 */
function eyeAspectRatio(landmarks, indices) {
    // Defensive: ensure all indices exist
    for (let idx of indices) {
        if (!landmarks[idx]) return 0
    }

    const p1 = landmarks[indices[0]]
    const p2 = landmarks[indices[1]]
    const p3 = landmarks[indices[2]]
    const p4 = landmarks[indices[3]]
    const p5 = landmarks[indices[4]]
    const p6 = landmarks[indices[5]]

    const vertical1 = dist(p2, p6)
    const vertical2 = dist(p3, p5)
    const horizontal = dist(p1, p4)
    if (horizontal === 0) return 0
    return (vertical1 + vertical2) / (2.0 * horizontal)
}

export default function Liveness() {
    const videoRef = useRef(null)
    const canvasRef = useRef(null)

    const [status, setStatus] = useState('idle')
    const [message, setMessage] = useState('Click Start to begin liveness check')
    const [blinkCount, setBlinkCount] = useState(0)
    const [snapshotDataUrl, setSnapshotDataUrl] = useState(null)

    const modelRef = useRef(null) // holds the detector
    const rafRef = useRef(null)
    const prevCentroidRef = useRef(null)
    const blinkCooldownRef = useRef(0)
    const runningRef = useRef(false)

    useEffect(() => {
        console.log('[useEffect] mounted')
        return () => {
            console.log('[useEffect] unmount -> stopping camera and loop')
            runningRef.current = false
            stopCamera()
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [])

    async function startCamera() {
        console.log('[startCamera] starting')
        setStatus('starting')
        setMessage('Requesting camera permission...')
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user' },
                audio: false,
            })
            console.log('[startCamera] got stream', stream)
            if (videoRef.current) {
                videoRef.current.srcObject = stream
                await videoRef.current.play()
                console.log('[startCamera] video playing', videoRef.current.videoWidth, videoRef.current.videoHeight)
            }
        } catch (err) {
            console.error('[startCamera] camera error', err)
            setStatus('failed')
            setMessage('Unable to access camera: ' + (err.message || err))
            return
        }

        setMessage('Loading model...')
        try {
            await loadModel()
        } catch (err) {
            console.error('[startCamera] loadModel failed', err)
            setStatus('failed')
            setMessage('Failed to load model: ' + (err.message || err))
            return
        }

        setStatus('running')
        setMessage('Please look into the camera and blink twice when prompted')
        runningRef.current = true
        runDetectionLoop()
    }

    function stopCamera() {
        console.log('[stopCamera] stopping')
        if (videoRef.current && videoRef.current.srcObject) {
            const tracks = videoRef.current.srcObject.getTracks()
            tracks.forEach((t) => {
                try {
                    t.stop()
                } catch (e) {
                    /* ignore */
                }
            })
            videoRef.current.srcObject = null
        }
        if (rafRef.current) {
            cancelAnimationFrame(rafRef.current)
            rafRef.current = null
        }
    }

    async function loadModel() {
        console.log('[loadModel] starting')
        if (modelRef.current) {
            console.log('[loadModel] model already loaded')
            return modelRef.current
        }

        try {
            const model = faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh
            const detectorConfig = {
                runtime: 'mediapipe', // using mediapipe runtime
                solutionPath: 'https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh', // mediapipe dependency
                maxFaces: 1,
            }
            console.log('[loadModel] creating detector with config', detectorConfig)
            modelRef.current = await faceLandmarksDetection.createDetector(model, detectorConfig)
            console.log('[loadModel] detector created', modelRef.current)
            return modelRef.current
        } catch (err) {
            console.error('[loadModel] error creating detector', err)
            throw err
        }
    }

    async function runDetectionLoop() {
        console.log('[runDetectionLoop] start')
        const video = videoRef.current
        const canvas = canvasRef.current
        if (!video || !canvas) {
            console.error('[runDetectionLoop] missing video or canvas refs')
            return
        }

        const ctx = canvas.getContext('2d')

        // Wait until we have video dimensions
        if (video.videoWidth === 0 || video.videoHeight === 0) {
            console.log('[runDetectionLoop] waiting for video dimensions')
            // try again after a short delay
            setTimeout(() => {
                if (runningRef.current) runDetectionLoop()
            }, 200)
            return
        }

        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
        console.log('[runDetectionLoop] canvas set', canvas.width, canvas.height)

        const BLINK_EAR_THRESHOLD = 0.25
        const BLINK_CONSECUTIVE_FRAMES = 2
        let consecutiveLowEar = 0

        const REQUIRED_BLINKS = 2
        let localBlinkCount = 0

        const REQUIRED_CENTROID_MOVEMENT = 0.02
        prevCentroidRef.current = null
        blinkCooldownRef.current = 0

        async function step() {
            if (!runningRef.current) {
                console.log('[step] runningRef false -> stop stepping')
                return
            }

            if (video.readyState < 2) {
                // not enough data yet
                rafRef.current = requestAnimationFrame(step)
                return
            }

            let predictions = []
            try {
                // use detector stored in modelRef
                predictions = await modelRef.current.estimateFaces(video)
            } catch (err) {
                console.error('[step] estimateFaces error', err)
            }

            ctx.clearRect(0, 0, canvas.width, canvas.height)

            console.log('[step] predictions length', predictions?.length ?? 0)

            if (predictions && predictions.length > 0) {
                const p = predictions[0]
                // prefer keypoints when using mediapipe runtime (objects {x,y,z,name})
                const landmarks = p.keypoints ?? p.scaledMesh ?? []
                console.log('[step] using landmarks length', landmarks.length)

                // defensive: ensure landmarks array is long enough for indices we need
                const safeForEyes =
                    landmarks.length > Math.max(...LEFT_EYE.concat(RIGHT_EYE)) &&
                    LEFT_EYE.every((i) => !!landmarks[i]) &&
                    RIGHT_EYE.every((i) => !!landmarks[i])

                if (!safeForEyes) {
                    console.warn('[step] landmarks not ready or missing indices for EAR calculation')
                }

                const leftEAR = safeForEyes ? eyeAspectRatio(landmarks, LEFT_EYE) : 0
                const rightEAR = safeForEyes ? eyeAspectRatio(landmarks, RIGHT_EYE) : 0
                const ear = (leftEAR + rightEAR) / 2.0

                console.log('[step] EAR values', { leftEAR, rightEAR, ear })

                // blink detection
                if (ear > 0 && ear < BLINK_EAR_THRESHOLD) {
                    consecutiveLowEar += 1
                } else {
                    if (consecutiveLowEar >= BLINK_CONSECUTIVE_FRAMES) {
                        if (blinkCooldownRef.current <= 0) {
                            localBlinkCount += 1
                            setBlinkCount(localBlinkCount)
                            blinkCooldownRef.current = 15
                            console.log('[step] blink registered, total:', localBlinkCount)
                        }
                    }
                    consecutiveLowEar = 0
                }
                if (blinkCooldownRef.current > 0) blinkCooldownRef.current -= 1

                // centroid calculation
                let centroid = { x: 0, y: 0 }
                if (landmarks.length > 0) {
                    const sum = landmarks.reduce(
                        (acc, v) => {
                            // if keypoints are objects {x,y} use those, otherwise array [x,y,z]
                            if (typeof v.x === 'number' && typeof v.y === 'number') {
                                return { x: acc.x + v.x, y: acc.y + v.y }
                            } else if (Array.isArray(v)) {
                                return { x: acc.x + v[0], y: acc.y + v[1] }
                            } else {
                                return acc
                            }
                        },
                        { x: 0, y: 0 }
                    )
                    centroid.x = sum.x / landmarks.length
                    centroid.y = sum.y / landmarks.length
                }

                const centroidNorm = { x: centroid.x / video.videoWidth, y: centroid.y / video.videoHeight }
                console.log('[step] centroidNorm', centroidNorm)

                let moved = false
                if (prevCentroidRef.current) {
                    const dx = Math.abs(centroidNorm.x - prevCentroidRef.current.x)
                    const dy = Math.abs(centroidNorm.y - prevCentroidRef.current.y)
                    if (dx > REQUIRED_CENTROID_MOVEMENT || dy > REQUIRED_CENTROID_MOVEMENT) moved = true
                }
                prevCentroidRef.current = centroidNorm

                // draw small overlay text for debugging
                ctx.font = '14px sans-serif'
                ctx.fillStyle = 'white'
                ctx.fillText(`EAR: ${ear.toFixed(3)}`, 10, 20)
                ctx.fillText(`Blinks: ${localBlinkCount}`, 10, 40)
                ctx.fillText(`Moved: ${moved ? 'yes' : 'no'}`, 10, 60)

                // success condition
                if (localBlinkCount >= REQUIRED_BLINKS && moved) {
                    console.log('[step] Success condition met. Passing liveness.')
                    setStatus('passed')
                    setMessage('Liveness check passed')

                    // snapshot
                    const snapCanvas = document.createElement('canvas')
                    snapCanvas.width = video.videoWidth
                    snapCanvas.height = video.videoHeight
                    const sctx = snapCanvas.getContext('2d')
                    sctx.drawImage(video, 0, 0, snapCanvas.width, snapCanvas.height)
                    const dataUrl = snapCanvas.toDataURL('image/jpeg', 0.9)
                    setSnapshotDataUrl(dataUrl)

                    // stop
                    runningRef.current = false
                    stopCamera()
                    return
                }
            } else {
                // no face detected
                ctx.font = '16px sans-serif'
                ctx.fillStyle = '#ffa'
                ctx.fillText('No face detected - please center your face', 20, 40)
            }

            rafRef.current = requestAnimationFrame(step)
        }

        // start loop
        rafRef.current = requestAnimationFrame(step)
    }

    function handleStart() {
        console.log('[handleStart] clicked')
        setBlinkCount(0)
        setSnapshotDataUrl(null)
        setStatus('starting')
        setMessage('Starting...')
        runningRef.current = true
        startCamera()
    }

    function handleReset() {
        console.log('[handleReset] clicked')
        runningRef.current = false
        stopCamera()
        setStatus('idle')
        setMessage('Click Start to begin liveness check')
        setBlinkCount(0)
        setSnapshotDataUrl(null)
        prevCentroidRef.current = null
        blinkCooldownRef.current = 0
    }

    return (
        <div className="liveness-card">
            <div className="video-wrap">
                <video ref={videoRef} playsInline muted className="video" />
                <canvas ref={canvasRef} className="overlay" />
            </div>

            <div className="controls">
                <div className="status">
                    <strong>Status:</strong> {status}
                    <div className="message">{message}</div>
                </div>

                <div className="actions">
                    <button onClick={handleStart} disabled={status === 'running' || status === 'starting'}>
                        Start
                    </button>
                    <button onClick={handleReset}>Reset</button>
                </div>

                <div className="metrics">
                    <div>Blinks: {blinkCount}</div>
                    {snapshotDataUrl && (
                        <div className="snapshot">
                            <h4>Snapshot (liveness passed)</h4>
                            <img src={snapshotDataUrl} alt="snapshot" style={{ maxWidth: '240px' }} />
                            <a href={snapshotDataUrl} download="liveness_snapshot.jpg">
                                Download snapshot
                            </a>
                        </div>
                    )}
                </div>
            </div>
        </div>
    )
}
