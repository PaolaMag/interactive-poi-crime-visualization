const STOPS = [
    { p: 0, c: [34, 197, 94] },
    { p: 50, c: [245, 158, 11] },
    { p: 100, c: [239, 68, 68] },
  ];
  
  export function colorDesdePercentil(pct) {
    const p = Math.max(0, Math.min(100, Number(pct) || 0));
  
    for (let i = 0; i < STOPS.length - 1; i++) {
      const a = STOPS[i];
      const b = STOPS[i + 1];
  
      if (p >= a.p && p <= b.p) {
        const t = (p - a.p) / (b.p - a.p);
  
        const rgb = a.c.map((v, j) =>
          Math.round(v + t * (b.c[j] - v))
        );
  
        return `rgb(${rgb.join(',')})`;
      }
    }
  
    return 'rgb(34,197,94)';
  }
  
  export function percentilContinuo(mu, p33, p66) {
    const logMu = Math.log1p(Math.max(Number(mu) || 0, 0));
    const logP33 = Math.log1p(Math.max(Number(p33) || 0, 0));
    const logP66 = Math.log1p(Math.max(Number(p66) || 0, 0));
  
    if (logMu <= 0) return 0;
  
    if (logMu <= logP33) {
      return 33 * (logMu / Math.max(logP33, 1e-6));
    }
  
    if (logMu <= logP66) {
      return 33 + 33 * ((logMu - logP33) / Math.max(logP66 - logP33, 1e-6));
    }
  
    const exceso = (logMu - logP66) / Math.max(logP66 - logP33, 1e-6);
  
    return Math.min(100, 66 + 34 * (1 - Math.exp(-exceso)));
  }
  
  export function getHistoricalColorContinuo(mu, scale) {
    const pct = percentilContinuo(
      mu,
      scale?.p33 ?? 0,
      scale?.p66 ?? 1
    );
  
    return colorDesdePercentil(pct);
  }