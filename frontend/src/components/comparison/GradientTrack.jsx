import React from 'react';

export default function GradientTrack({ pct = 0 }) {
  const c = Math.max(0, Math.min(100, Number(pct) || 0));

  return (
    <div
      style={{
        position: 'relative',
        height: 8,
        borderRadius: 999,
        background:
          'linear-gradient(90deg,#22c55e 0%,#f59e0b 50%,#ef4444 100%)',
      }}
    >
      <div
        style={{
          position: 'absolute',
          left: `calc(${c}% - 5px)`,
          top: -2,
          width: 10,
          height: 12,
          borderRadius: 6,
          background: '#fff',
          border: '2px solid #0f172a',
          boxShadow: '0 1px 4px rgba(15,23,42,.35)',
        }}
      />
    </div>
  );
}