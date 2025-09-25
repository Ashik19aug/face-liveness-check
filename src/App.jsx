import React from 'react'
import Liveness from './components/Liveness'


export default function App() {
    return (
        <div className="app-container">
            <header>
                <h1>React Liveness Starter</h1>
                <p>Browser-based liveness check: blink + movement (demo)</p>
            </header>
            <main>
                <Liveness />
            </main>
            <footer>
                <small>Built with MediaPipe via TensorFlow.js face-landmarks-detection</small>
            </footer>
        </div>
    )
}