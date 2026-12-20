import React, { useEffect, useRef, useState } from 'react';
import styles from '../styles';

const DETECTOR_TARGET_SIZE = 1024;

const LABEL_COLORS = [
  '#ef4444',
  '#f59e0b',
  '#38bdf8',
  '#a855f7',
  '#22c55e',
  '#ec4899',
];

function getColorForLabel(label) {
  if (!label) return '#ef4444';
  if (label.toLowerCase() === 'damaged') return '#ef4444';
  let hash = 0;
  for (let i = 0; i < label.length; i += 1) {
    hash = label.charCodeAt(i) + ((hash << 5) - hash);
  }
  return LABEL_COLORS[Math.abs(hash) % LABEL_COLORS.length];
}

function DetectionCanvas({ imageSrc, detections = [] }) {
  const canvasRef = useRef(null);
  const [showBoxes, setShowBoxes] = useState(true);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imageSrc) return;

    const ctx = canvas.getContext('2d');
    const img = new Image();

    img.onload = () => {
      canvas.width = img.naturalWidth || img.width;
      canvas.height = img.naturalHeight || img.height;

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      if (!showBoxes || !Array.isArray(detections) || detections.length === 0) {
        return;
      }

      // ObjectDetector redimensiona internamente a 1024x1024 antes de inferir.
      // Reescalamos cada bounding box de [0..1024] al tamaño real de la imagen.
      const scaleX = canvas.width / DETECTOR_TARGET_SIZE;
      const scaleY = canvas.height / DETECTOR_TARGET_SIZE;
      const lineWidth = Math.max(2, Math.round(canvas.width / 260));
      const fontSize = Math.max(13, Math.round(canvas.width / 42));

      ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      ctx.textBaseline = 'top';

      detections.forEach((det) => {
        if (!det || !Array.isArray(det.box) || det.box.length !== 4) return;
        const [xmin, ymin, xmax, ymax] = det.box;
        const x = xmin * scaleX;
        const y = ymin * scaleY;
        const w = (xmax - xmin) * scaleX;
        const h = (ymax - ymin) * scaleY;
        const color = getColorForLabel(det.label);

        ctx.fillStyle = `${color}28`;
        ctx.fillRect(x, y, w, h);

        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.strokeRect(x, y, w, h);

        const pct = typeof det.score === 'number' ? `${(det.score * 100).toFixed(1)}%` : '';
        const text = `${det.label || 'objeto'} ${pct}`.trim();
        const padX = 6;
        const padY = 4;
        const textWidth = ctx.measureText(text).width;
        const badgeHeight = fontSize + padY * 2;
        const badgeY = y - badgeHeight >= 0 ? y - badgeHeight : y;

        ctx.fillStyle = color;
        ctx.fillRect(x, badgeY, textWidth + padX * 2, badgeHeight);

        ctx.fillStyle = '#ffffff';
        ctx.fillText(text, x + padX, badgeY + padY);
      });
    };

    img.src = imageSrc;
  }, [imageSrc, detections, showBoxes]);

  const handleDownload = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = 'claimvision_detecciones.png';
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  if (!imageSrc) return null;

  return (
    <div>
      <div style={styles.canvasToolbar}>
        <span style={{ fontSize: '0.82rem', color: '#94a3b8' }}>
          {Array.isArray(detections) ? detections.length : 0} detección(es) proyectadas sobre imagen original
        </span>
        <div style={{ display: 'flex', gap: '8px' }}>
          <button
            type="button"
            style={styles.smallBtn}
            onClick={() => setShowBoxes((prev) => !prev)}
          >
            {showBoxes ? 'Ocultar cajas' : 'Mostrar cajas'}
          </button>
          <button type="button" style={styles.smallBtn} onClick={handleDownload}>
            Descargar PNG
          </button>
        </div>
      </div>
      <canvas ref={canvasRef} style={styles.canvas} />
    </div>
  );
}

export default DetectionCanvas;
