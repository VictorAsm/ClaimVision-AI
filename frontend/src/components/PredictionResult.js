import React from 'react';
import DetectionCanvas from './DetectionCanvas';
import styles from '../styles';

const SCORE_COLORS = {
  damaged: '#ef4444',
  good: '#22c55e',
  unknown: '#f59e0b',
};

const SCORE_LABELS = {
  damaged: 'Vehículo dañado (damaged)',
  good: 'Sin daños aparentes (good)',
  unknown: 'Imagen no válida / desconocida (unknown)',
};

function getVerdictTone(status, scores) {
  if (status !== 'OK' || !scores || typeof scores !== 'object') {
    return 'warning';
  }
  const entries = Object.entries(scores).filter(([, v]) => typeof v === 'number');
  if (entries.length === 0) return 'warning';
  const [topClass] = entries.reduce((best, cur) => (cur[1] > best[1] ? cur : best));
  if (topClass === 'damaged') return 'danger';
  if (topClass === 'good') return 'success';
  return 'warning';
}

function PredictionResult({ data, previewImage, isLoading }) {
  if (isLoading) {
    return (
      <div style={styles.card}>
        <h2 style={styles.cardTitle}>2. Resultado del Peritaje</h2>
        <div style={styles.emptyState}>
          Ejecutando clasificación de daño, detección de piezas y síntesis pericial...
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div style={styles.card}>
        <h2 style={styles.cardTitle}>2. Resultado del Peritaje</h2>
        <div style={styles.emptyState}>
          Cargá los datos del siniestro y una fotografía para ver el dictamen pericial,
          las probabilidades del clasificador y las detecciones dibujadas sobre el canvas.
        </div>
      </div>
    );
  }

  const scores = data?.data?.damaged_scores;
  const detections = data?.data?.detected_objects;
  const hasScoreObj = scores && typeof scores === 'object' && !Array.isArray(scores);
  const hasDetections = Array.isArray(detections);
  const tone = getVerdictTone(data?.status, scores);

  return (
    <div style={styles.card}>
      <h2 style={styles.cardTitle}>2. Resultado del Peritaje ({data?.status || 'RESPUESTA'})</h2>

      <div style={styles.verdictBox(tone)}>
        {data?.msg || 'Sin dictamen devuelto por el servidor.'}
      </div>

      {previewImage && (
        <>
          <div style={styles.sectionTitle}>Detección Visual (Canvas)</div>
          <DetectionCanvas
            imageSrc={previewImage}
            detections={hasDetections ? detections : []}
          />
        </>
      )}

      <div style={styles.sectionTitle}>Clasificación Global (Keras)</div>
      {hasScoreObj ? (
        Object.entries(scores).map(([label, rawScore]) => {
          const pct = typeof rawScore === 'number' ? rawScore * 100 : 0;
          return (
            <div key={label} style={styles.scoreRow}>
              <div style={styles.scoreHeader}>
                <span>{SCORE_LABELS[label] || label}</span>
                <strong>{pct.toFixed(2)}%</strong>
              </div>
              <div style={styles.progressTrack}>
                <div style={styles.progressFill(pct, SCORE_COLORS[label] || '#38bdf8')} />
              </div>
            </div>
          );
        })
      ) : (
        <div style={{ fontSize: '0.88rem', color: '#fde68a' }}>
          {typeof scores === 'string' ? scores : 'Sin puntajes disponibles.'}
        </div>
      )}

      <div style={styles.sectionTitle}>
        Detecciones de Piezas / Daños (Faster R-CNN)
      </div>
      {hasDetections ? (
        detections.length > 0 ? (
          detections.map((item, idx) => (
            <div key={`${item.label}-${idx}`} style={styles.detectionItem}>
              <div>
                <strong style={{ color: '#f8fafc' }}>{item.label}</strong>
                <div style={{ fontSize: '0.76rem', color: '#94a3b8', marginTop: '2px' }}>
                  Box (1024px): [{item.box.map((v) => Math.round(v)).join(', ')}]
                </div>
              </div>
              <span
                style={{
                  padding: '4px 8px',
                  borderRadius: '6px',
                  backgroundColor: 'rgba(239, 68, 68, 0.16)',
                  color: '#fca5a5',
                  fontWeight: 600,
                }}
              >
                {(item.score * 100).toFixed(1)}%
              </span>
            </div>
          ))
        ) : (
          <div style={{ fontSize: '0.86rem', color: '#94a3b8' }}>
            No se detectaron regiones sobre el umbral de confianza.
          </div>
        )
      ) : (
        <div style={{ fontSize: '0.88rem', color: '#fde68a' }}>
          {typeof detections === 'string' ? detections : 'Sin detecciones disponibles.'}
        </div>
      )}
    </div>
  );
}

export default PredictionResult;
