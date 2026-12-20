import React, { useState } from 'react';
import styles from '../styles';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000';

const DEFAULT_CLAIM = {
  numero: 'SIN987654321',
  fecha: '2026-12-20T15:30:00Z',
  direccion: 'Av. Principal 123',
  pais: 'Argentina',
  descripcion: 'Colisión con otro vehículo en un cruce de semáforo con daños visibles.',
};

function buildDefaultJson(claim) {
  return JSON.stringify(
    {
      siniestro: {
        numero: claim.numero,
        fecha: claim.fecha,
        ubicacion: {
          direccion: claim.direccion,
          pais: claim.pais,
        },
        descripcion: claim.descripcion,
      },
    },
    null,
    2
  );
}

function AccidentReportForm({
  setPredictionResult,
  setPreviewImage,
  isLoading,
  setIsLoading,
}) {
  const [mode, setMode] = useState('form');
  const [formState, setFormState] = useState(DEFAULT_CLAIM);
  const [jsonInput, setJsonInput] = useState(() => buildDefaultJson(DEFAULT_CLAIM));
  const [base64Image, setBase64Image] = useState('');
  const [fileName, setFileName] = useState('');
  const [errorMsg, setErrorMsg] = useState('');

  const handleFieldChange = (field) => (e) => {
    const next = { ...formState, [field]: e.target.value };
    setFormState(next);
    setJsonInput(buildDefaultJson(next));
  };

  const handleImageChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg('');
    setFileName(file.name);

    const reader = new FileReader();
    reader.onloadend = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : '';
      setBase64Image(dataUrl);
      setPreviewImage(dataUrl);
    };
    reader.readAsDataURL(file);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErrorMsg('');

    if (!base64Image) {
      setErrorMsg('Seleccioná una imagen del vehículo antes de enviar.');
      return;
    }

    let siniestroPayload;
    if (mode === 'json') {
      try {
        siniestroPayload = JSON.parse(jsonInput);
      } catch {
        setErrorMsg('El JSON ingresado no tiene formato válido.');
        return;
      }
    } else {
      siniestroPayload = {
        siniestro: {
          numero: formState.numero.trim() || 'S/N',
          fecha: formState.fecha.trim() || new Date().toISOString(),
          ubicacion: {
            direccion: formState.direccion.trim() || 'No especificada',
            pais: formState.pais.trim() || 'Argentina',
          },
          descripcion: formState.descripcion.trim() || 'Sin descripción adicional',
        },
      };
    }

    setIsLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          siniestro: siniestroPayload,
          image: base64Image,
        }),
      });

      const result = await response.json();
      if (!response.ok) {
        throw new Error(result?.error || `Error HTTP ${response.status}`);
      }

      setPredictionResult(result);
    } catch (error) {
      setErrorMsg(
        error?.message || 'No se pudo conectar con el backend en http://localhost:5000.'
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div style={styles.card}>
      <h2 style={styles.cardTitle}>1. Datos del Siniestro y Evidencia</h2>

      <div style={styles.tabRow}>
        <button
          type="button"
          style={styles.tabBtn(mode === 'form')}
          onClick={() => setMode('form')}
        >
          Formulario guiado
        </button>
        <button
          type="button"
          style={styles.tabBtn(mode === 'json')}
          onClick={() => setMode('json')}
        >
          JSON avanzado (Postman)
        </button>
      </div>

      <form onSubmit={handleSubmit}>
        {mode === 'form' ? (
          <>
            <div style={styles.fieldRow}>
              <div style={styles.fieldGroup}>
                <label style={styles.label} htmlFor="claim-numero">
                  Número de siniestro
                </label>
                <input
                  id="claim-numero"
                  type="text"
                  style={styles.input}
                  value={formState.numero}
                  onChange={handleFieldChange('numero')}
                />
              </div>
              <div style={styles.fieldGroup}>
                <label style={styles.label} htmlFor="claim-fecha">
                  Fecha (ISO)
                </label>
                <input
                  id="claim-fecha"
                  type="text"
                  style={styles.input}
                  value={formState.fecha}
                  onChange={handleFieldChange('fecha')}
                />
              </div>
            </div>

            <div style={styles.fieldRow}>
              <div style={styles.fieldGroup}>
                <label style={styles.label} htmlFor="claim-direccion">
                  Dirección
                </label>
                <input
                  id="claim-direccion"
                  type="text"
                  style={styles.input}
                  value={formState.direccion}
                  onChange={handleFieldChange('direccion')}
                />
              </div>
              <div style={styles.fieldGroup}>
                <label style={styles.label} htmlFor="claim-pais">
                  País
                </label>
                <input
                  id="claim-pais"
                  type="text"
                  style={styles.input}
                  value={formState.pais}
                  onChange={handleFieldChange('pais')}
                />
              </div>
            </div>

            <div style={styles.fieldGroup}>
              <label style={styles.label} htmlFor="claim-desc">
                Descripción declarada
              </label>
              <textarea
                id="claim-desc"
                rows="3"
                style={styles.textarea}
                value={formState.descripcion}
                onChange={handleFieldChange('descripcion')}
              />
            </div>
          </>
        ) : (
          <div style={styles.fieldGroup}>
            <label style={styles.label} htmlFor="claim-json">
              Payload `siniestro` (JSON)
            </label>
            <textarea
              id="claim-json"
              className="mono"
              rows="11"
              style={styles.textarea}
              value={jsonInput}
              onChange={(e) => setJsonInput(e.target.value)}
              placeholder='{"siniestro": {"numero": "...", ...}}'
            />
          </div>
        )}

        <div style={styles.fieldGroup}>
          <label style={styles.label} htmlFor="claim-image">
            Fotografía del vehículo (JPG / PNG)
          </label>
          <div style={styles.uploadBox}>
            <input
              id="claim-image"
              type="file"
              accept="image/jpeg,image/png,image/jpg"
              onChange={handleImageChange}
              style={{ color: '#cbd5e1', maxWidth: '100%' }}
            />
            {fileName && (
              <div style={{ marginTop: '6px', fontSize: '0.8rem', color: '#94a3b8' }}>
                Archivo seleccionado: {fileName}
              </div>
            )}
            {base64Image && (
              <div>
                <img
                  src={base64Image}
                  alt="Vista previa del siniestro"
                  style={styles.previewThumb}
                />
              </div>
            )}
          </div>
        </div>

        <button type="submit" disabled={isLoading} style={styles.submitBtn(isLoading)}>
          {isLoading ? 'Analizando con Keras + Faster R-CNN + Gemini...' : 'Analizar Siniestro'}
        </button>

        {errorMsg && <div style={styles.errorBanner}>{errorMsg}</div>}
      </form>
    </div>
  );
}

export default AccidentReportForm;
