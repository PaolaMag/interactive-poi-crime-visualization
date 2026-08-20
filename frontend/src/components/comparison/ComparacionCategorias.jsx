import React from 'react';
import {
  CATEGORIAS,
  CATEGORIAS_ORDEN,
} from '../../config/catalogs';
import GradientTrack from './GradientTrack';

export default function ComparacionCategorias({
  resultados,
  categoriaActiva,
  onSelect,
  compact = false,
}) {
  if (!resultados) return null;

  const contextoAmbiental =
    resultados.bares?.contexto_ambiental ||
    resultados.salud?.contexto_ambiental ||
    resultados.educacion?.contexto_ambiental ||
    resultados.policia?.contexto_ambiental;

  return (
    <div style={comparisonBox}>
      <div style={comparisonTitle}>
        Comparison of 4 categories · same point
      </div>

      {CATEGORIAS_ORDEN.map((cat) => {
        const r = resultados[cat];
        const cfg = CATEGORIAS[cat];

        if (!r) return null;

        const Icon = cfg.icon;
        const pct = Number(r.percentil_categoria ?? r.percentil_global ?? 0);
        const color = r.color_gradiente || r.color_categoria || r.color;

        return (
          <button
            key={cat}
            type="button"
            onClick={() => onSelect?.(cat)}
            style={{
              ...comparisonRow,
              outline:
                cat === categoriaActiva
                  ? '2px solid #2563eb'
                  : '1px solid rgba(148,163,184,.18)',
              background:
                cat === categoriaActiva
                  ? 'rgba(37,99,235,.16)'
                  : 'rgba(15,23,42,.55)',
              cursor: onSelect ? 'pointer' : 'default',
            }}
          >
            <Icon size={14} color={cfg.color} />

            <span style={comparisonLabel}>
              {cfg.short}
            </span>

            <div style={{ flex: 1 }}>
              <GradientTrack pct={pct} />
            </div>

            <span style={{ ...comparisonValue, color }}>
              {pct.toFixed(0)}
            </span>
          </button>
        );
      })}

      {contextoAmbiental && (
        <div style={{ marginTop: 10 }}>
          <div style={comparisonSubtitle}>
            Shared location baseline
          </div>

          <GradientTrack pct={contextoAmbiental.percentil} />

          {!compact && (
            <p style={hintText}>
              Location μ  = {contextoAmbiental.mu}.This baseline is shared by all four POI categories and represents the historical intensity of the selected area.
            </p>
          )}
        </div>
      )}
    </div>
  );
}

const comparisonBox = {
  background: 'rgba(15,23,42,.82)',
  border: '1px solid rgba(148,163,184,.18)',
  borderRadius: 14,
  padding: 12,
};

const comparisonTitle = {
  color: '#f8fafc',
  fontSize: 12,
  fontWeight: 800,
  marginBottom: 10,
};

const comparisonRow = {
  width: '100%',
  display: 'grid',
  gridTemplateColumns: '18px 64px 1fr 32px',
  alignItems: 'center',
  gap: 8,
  border: 'none',
  borderRadius: 10,
  padding: '8px 9px',
  marginBottom: 7,
  color: '#e5e7eb',
};

const comparisonLabel = {
  fontSize: 11,
  fontWeight: 700,
  textAlign: 'left',
};

const comparisonValue = {
  fontSize: 12,
  fontWeight: 900,
  textAlign: 'right',
};

const comparisonSubtitle = {
  color: '#bfdbfe',
  fontSize: 10,
  fontWeight: 800,
  textTransform: 'uppercase',
  letterSpacing: '.05em',
  marginBottom: 7,
};

const hintText = {
  margin: '8px 0 0',
  color: '#94a3b8',
  fontSize: 11,
  lineHeight: 1.4,
};