import React, { useState } from 'react';
import AccidentReportForm from './components/AccidentReportForm';
import PredictionResult from './components/PredictionResult';
import styles from './styles';

function App() {
  const [predictionResult, setPredictionResult] = useState(null);
  const [previewImage, setPreviewImage] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  return (
    <div style={styles.appContainer}>
      <header style={styles.header}>
        <div>
          <h1 style={styles.mainTitle}>ClaimVision-AI</h1>
          <p style={styles.subtitleHeader}>
            Evaluación multimodal de siniestros vehiculares (Keras + Faster R-CNN + Gemini)
          </p>
        </div>
        <span style={styles.apiBadge}>POST /api/predict</span>
      </header>

      <main style={styles.contentGrid}>
        <AccidentReportForm
          setPredictionResult={setPredictionResult}
          setPreviewImage={setPreviewImage}
          isLoading={isLoading}
          setIsLoading={setIsLoading}
        />
        <PredictionResult
          data={predictionResult}
          previewImage={previewImage}
          isLoading={isLoading}
        />
      </main>
    </div>
  );
}

export default App;
