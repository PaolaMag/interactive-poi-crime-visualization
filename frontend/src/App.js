import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  MapContainer,
  TileLayer,
  Pane,
  Circle,
  Marker,
  Popup,
  useMapEvents,
  CircleMarker,
  Tooltip,
} from 'react-leaflet';

import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

import {
  MapPin,
  Activity,
  Radar,
  Layers,
  Trash2,
  Info,
  Building2,
  Crosshair,
} from 'lucide-react';

import {
  CATEGORIAS,
  CATEGORIAS_ORDEN,
  MODELOS,
  RIESGO,
} from './config/catalogs';

import {
  obtenerPoisReferencia,
  obtenerHistorialCampanas,
  comparar4Categorias,
} from './services/simulationApi';

import {
  getHistoricalColorContinuo,
} from './utils/colorScale';

import ComparacionCategorias from './components/comparison/ComparacionCategorias';

function ClicMapa({ onMapClick }) {
  useMapEvents({
    click(e) {
      onMapClick(e.latlng.lat, e.latlng.lng);
    },
  });

  return null;
}

const getLucidePath = (categoria) => {
  switch (categoria) {
    case 'bares':
      return `
        <path d="M5 8h11v10a3 3 0 0 1-3 3H8a3 3 0 0 1-3-3V8z"/>
        <path d="M16 10h2a3 3 0 0 1 0 6h-2"/>
        <path d="M8 8V5"/>
        <path d="M11 8V5"/>
        <path d="M14 8V5"/>
      `;
    case 'salud':
      return `
        <path d="M3 21h18"/>
        <path d="M5 21V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16"/>
        <path d="M9 21v-5h6v5"/>
        <path d="M12 7v6"/>
        <path d="M9 10h6"/>
      `;
    case 'educacion':
      return `
        <path d="M22 10L12 5 2 10l10 5 10-5z"/>
        <path d="M6 12v5c3 3 9 3 12 0v-5"/>
      `;
    case 'policia':
      return `
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
        <path d="M9 12l2 2 4-4"/>
      `;
    default:
      return `
        <path d="M21 10c0 7-9 12-9 12S3 17 3 10a9 9 0 1 1 18 0z"/>
        <circle cx="12" cy="10" r="3"/>
      `;
  }
};

const getPoiIcon = (categoria, borderColor = '#111827', isSimulation = false) => {
  const size = isSimulation ? 40 : 26;
  const iconSize = isSimulation ? 20 : 14;
  const border = isSimulation ? 3 : 2;

  const html = `
    <div style="
      width:${size}px;
      height:${size}px;
      border-radius:50%;
      background:#ffffff;
      border:${border}px solid ${borderColor};
      box-shadow:0 8px 18px rgba(15,23,42,.28), 0 0 0 3px rgba(255,255,255,.75);
      display:flex;
      justify-content:center;
      align-items:center;
    ">
      <svg width="${iconSize}" height="${iconSize}" viewBox="0 0 24 24" fill="none"
        stroke="#111827" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
        ${getLucidePath(categoria)}
      </svg>
    </div>
  `;

  return L.divIcon({
    html,
    className: 'poi-div-icon',
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
    popupAnchor: [0, -size / 2],
  });
};

const getForecastHorizon = (year) => Math.max(0, Number(year) - 2025);

const getConfidence = (year) => {
  const horizon = getForecastHorizon(year);

  if (horizon === 0) {
    return {
      label: 'Base year',
      short: 'High confidence',
      color: '#10b981',
    };
  }

  if (horizon <= 2) {
    return {
      label: `+${horizon} yr forecast`,
      short: 'Medium confidence',
      color: '#f59e0b',
    };
  }

  return {
    label: `+${horizon} yr forecast`,
    short: 'Low confidence',
    color: '#f43f5e',
  };
};

const getResultadoColor = (resultado) => {
  return (
    resultado?.color_gradiente ||
    resultado?.color_categoria ||
    resultado?.color_global ||
    resultado?.color ||
    '#22c55e'
  );
};

const getResultadoPercentil = (resultado) => {
  return Number(
    resultado?.percentil_categoria ??
    resultado?.percentil_global ??
    0
  );
};

const getResultadoRadio = (resultado) => {
  return Number(
    resultado?.radio_visual ||
    Number(resultado?.sigma_visual || 0) * 3 ||
    Number(resultado?.sigma || 0) * 3 ||
    60
  );
};

function App() {
  const [modeloSeleccionado, setModeloSeleccionado] = useState('gnn');
  const [anioProyectado, setAnioProyectado] = useState(2025);
  const [categoriaSeleccionada, setCategoriaSeleccionada] = useState('bares');

  const [puntos, setPuntos] = useState([]);
  const [ultimoPunto, setUltimoPunto] = useState(null);

  const [poisReferencia, setPoisReferencia] = useState([]);
  const [soloCategoriaActiva, setSoloCategoriaActiva] = useState(false);
  const [mostrarPois, setMostrarPois] = useState(true);
  const [mapaBase, setMapaBase] = useState('voyager');

  const posicionInicial = [37.7749, -122.4194];
  const forecastInfo = getConfidence(anioProyectado);

  const [puntoActivoId, setPuntoActivoId] = useState(null);
  const [actualizandoPunto, setActualizandoPunto] = useState(false);
  const [placementMode, setPlacementMode] = useState('update');

  const [vistaActiva, setVistaActiva] = useState('simulador');
  const requestSeq = useRef(0);

  const [anioHistorico, setAnioHistorico] = useState(2025);
  const [campanasHistoricas, setCampanasHistoricas] = useState([]);
  const [escalaHistorica, setEscalaHistorica] = useState({
    mu_lo: 0,
    mu_hi: 1,
    sigma_lo: 0,
    sigma_hi: 1,
    p33: 0,
    p66: 1,
  });
  const [cargandoHistorico, setCargandoHistorico] = useState(false);

  useEffect(() => {
    obtenerPoisReferencia()
      .then((pois) => setPoisReferencia(pois))
      .catch((err) => console.error('No se pudieron cargar los POIs:', err));
  }, []);

  useEffect(() => {
    if (vistaActiva !== 'historico') return;

    setCargandoHistorico(true);

    obtenerHistorialCampanas({
      categoria: categoriaSeleccionada,
      anio: anioHistorico,
    })
      .then((data) => {
        setCampanasHistoricas(data.items || []);
        setEscalaHistorica(
          data.scale || {
            mu_lo: 0,
            mu_hi: 1,
            sigma_lo: 0,
            sigma_hi: 1,
            p33: 0,
            p66: 1,
          }
        );
      })
      .catch((err) => {
        console.error('No se pudo cargar el histórico de campanas:', err);
        setCampanasHistoricas([]);
      })
      .finally(() => {
        setCargandoHistorico(false);
      });
  }, [vistaActiva, categoriaSeleccionada, anioHistorico]);

  const construirPuntoComparativo = (data, id) => {
    return {
      id,

      lat: Number(data.lat),
      lon: Number(data.lon),

      modelo: data.modelo,
      anio: Number(data.anio),

      porCategoria: data.resultados || {},
      poisCercanos: data.pois_cercanos || [],

      esBase: data.es_anio_base,
      forecastHorizon:
        data.forecast_horizon || Math.max(0, Number(data.anio) - 2025),
      confidence: data.confidence || 'high',
      inferencia: data.inferencia,

      renderKey: `${id}-${data.modelo}-${data.anio}`,
    };
  };

  const consultarComparacionCompleta = async ({
    lat,
    lon,
    id,
    reemplazar = false,
    modeloOverride = modeloSeleccionado,
    anioOverride = anioProyectado,
  }) => {
    const seq = ++requestSeq.current;

    setActualizandoPunto(true);

    try {
      const data = await comparar4Categorias({
        lat,
        lon,
        modelo: modeloOverride,
        anio: Number(anioOverride),
      });

      if (seq !== requestSeq.current) {
        console.warn('[FRONTEND] Ignoring stale response:', data);
        return;
      }

      const nuevoPunto = construirPuntoComparativo(data, id);

      setPuntos((prev) => {
        const existe = prev.some((p) => p.id === id);

        if (reemplazar && existe) {
          return prev.map((p) => (p.id === id ? nuevoPunto : p));
        }

        return [...prev, nuevoPunto];
      });

      setPuntoActivoId(id);
      setUltimoPunto(nuevoPunto);
    } catch (err) {
      console.error('Error en comparación de 4 categorías:', err);
    } finally {
      if (seq === requestSeq.current) {
        setActualizandoPunto(false);
      }
    }
  };

  const recalcularPuntoActivo = async ({
    nuevoModelo = modeloSeleccionado,
    nuevoAnio = anioProyectado,
  }) => {
    if (vistaActiva !== 'simulador') return;
    if (!puntoActivoId) return;

    const puntoActivo = puntos.find((p) => p.id === puntoActivoId);
    if (!puntoActivo) return;

    await consultarComparacionCompleta({
      lat: puntoActivo.lat,
      lon: puntoActivo.lon,
      id: puntoActivo.id,
      reemplazar: true,
      modeloOverride: nuevoModelo,
      anioOverride: nuevoAnio,
    });
  };

  const handleCategoriaSeleccionada = (e) => {
    setCategoriaSeleccionada(e.target.value);
  };

  const handleModeloSeleccionado = async (e) => {
    const nuevoModelo = e.target.value;

    setModeloSeleccionado(nuevoModelo);

    await recalcularPuntoActivo({
      nuevoModelo,
      nuevoAnio: anioProyectado,
    });
  };

  const handleAnioProyectado = async (nuevoAnio) => {
    const anioNumerico = Number(nuevoAnio);

    setAnioProyectado(anioNumerico);

    await recalcularPuntoActivo({
      nuevoModelo: modeloSeleccionado,
      nuevoAnio: anioNumerico,
    });
  };

  const handleMapClick = async (lat, lng) => {
    const id =
      placementMode === 'update' && puntoActivoId
        ? puntoActivoId
        : `poi-${Date.now()}-${Math.random().toString(16).slice(2)}`;

    await consultarComparacionCompleta({
      lat,
      lon: lng,
      id,
      reemplazar: placementMode === 'update' && Boolean(puntoActivoId),
      modeloOverride: modeloSeleccionado,
      anioOverride: anioProyectado,
    });
  };

  const limpiarSimulacion = () => {
    setPuntos([]);
    setUltimoPunto(null);
    setPuntoActivoId(null);
  };

  const poisVisibles = useMemo(() => {
    if (!mostrarPois) return [];
    return poisReferencia;
  }, [poisReferencia, mostrarPois]);

  const conteoPorCategoria = useMemo(() => {
    const conteo = {};

    poisReferencia.forEach((p) => {
      conteo[p.categoria] = (conteo[p.categoria] || 0) + 1;
    });

    return conteo;
  }, [poisReferencia]);

  const resultadoUltimoActivo =
    ultimoPunto?.porCategoria?.[categoriaSeleccionada] || null;

  const colorUltimoActivo = getResultadoColor(resultadoUltimoActivo);

  return (
    <div style={layout}>
      <aside style={sidebar}>
        <div style={headerBlock}>
          <h2 style={title}>Urban Impact Simulator</h2>
          <p style={subtitle}>
            Spatial assessment of new POIs based on predicted crime intensity.
          </p>
        </div>

        <div style={tabContainer}>
          <button
            type="button"
            onClick={() => setVistaActiva('simulador')}
            style={{
              ...tabButton,
              ...(vistaActiva === 'simulador' ? tabButtonActive : {}),
            }}
          >
            POI Simulator
          </button>

          <button
            type="button"
            onClick={() => setVistaActiva('historico')}
            style={{
              ...tabButton,
              ...(vistaActiva === 'historico' ? tabButtonActive : {}),
            }}
          >
            Historical Fields
          </button>
        </div>

        <PanelSection title="Infrastructure type" icon={Building2}>
          <Select
            value={categoriaSeleccionada}
            onChange={handleCategoriaSeleccionada}
          >
            <option value="bares">Bars / nightlife</option>
            <option value="salud">Health facilities</option>
            <option value="educacion">Educational facilities</option>
            <option value="policia">Police stations</option>
          </Select>

          {vistaActiva === 'simulador' && (
            <p style={hintText}>
              Changing the category only changes the active lens. The simulated
              point keeps the four category predictions.
            </p>
          )}
        </PanelSection>

        {vistaActiva === 'simulador' && (
          <div>
            <PanelSection title="Inference model" icon={Activity}>
              <Select
                value={modeloSeleccionado}
                onChange={handleModeloSeleccionado}
              >
                <option value="gnn">Gated ST-GNN</option>
                <option value="xgboost">XGBoost</option>
                <option value="svr">SVR</option>
              </Select>
            </PanelSection>

            <PanelSection title="Projection year" icon={Radar}>
              <div style={yearHeaderRow}>
                <span style={yearLarge}>{anioProyectado}</span>

                <span
                  style={{
                    ...forecastPill,
                    color: forecastInfo.color,
                    borderColor: `${forecastInfo.color}55`,
                    background: `${forecastInfo.color}14`,
                  }}
                >
                  {forecastInfo.label}
                </span>
              </div>

              <input
                type="range"
                min="2025"
                max="2030"
                value={anioProyectado}
                onChange={(e) => handleAnioProyectado(parseInt(e.target.value))}
                style={yearSlider}
              />

              <div style={yearTicks}>
                {[2025, 2026, 2027, 2028, 2029, 2030].map((year) => (
                  <button
                    key={year}
                    type="button"
                    onClick={() => handleAnioProyectado(year)}
                    style={{
                      ...yearTickButton,
                      color: year === anioProyectado ? '#f8fafc' : '#64748b',
                      background:
                        year === anioProyectado ? '#2563eb' : 'transparent',
                    }}
                  >
                    {year}
                  </button>
                ))}
              </div>

              <div style={{ ...confidenceLine, color: forecastInfo.color }}>
                {forecastInfo.short}
              </div>
            </PanelSection>

            <PanelSection title="Simulation mode" icon={Crosshair}>
              <div style={modeToggle}>
                <button
                  type="button"
                  onClick={() => setPlacementMode('update')}
                  style={{
                    ...modeButton,
                    ...(placementMode === 'update' ? modeButtonActive : {}),
                  }}
                >
                  Update active POI
                </button>

                <button
                  type="button"
                  onClick={() => setPlacementMode('add')}
                  style={{
                    ...modeButton,
                    ...(placementMode === 'add' ? modeButtonActive : {}),
                  }}
                >
                  Add new POI
                </button>
              </div>

              <p style={hintText}>
                {placementMode === 'update'
                  ? 'Click selects one simulated POI. Model/year changes recalculate that same location.'
                  : 'Each map click adds a new simulated POI with four category predictions.'}
              </p>

              {actualizandoPunto && (
                <p style={{ ...hintText, color: '#bfdbfe', fontWeight: 800 }}>
                  Updating simulated point...
                </p>
              )}
            </PanelSection>
          </div>
        )}

        {vistaActiva === 'historico' && (
          <PanelSection title="Historical year" icon={Radar}>
            <div style={yearHeaderRow}>
              <span style={yearLarge}>{anioHistorico}</span>

              <span style={forecastPill}>
                Observed field
              </span>
            </div>

            <input
              type="range"
              min="2018"
              max="2025"
              value={anioHistorico}
              onChange={(e) => setAnioHistorico(parseInt(e.target.value))}
              style={yearSlider}
            />

            <div style={yearTicks}>
              {[2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025].map((year) => (
                <button
                  key={year}
                  type="button"
                  onClick={() => setAnioHistorico(year)}
                  style={{
                    ...yearTickButton,
                    color: year === anioHistorico ? '#f8fafc' : '#64748b',
                    background:
                      year === anioHistorico ? '#2563eb' : 'transparent',
                  }}
                >
                  {year}
                </button>
              ))}
            </div>

            <p style={hintText}>
              This view shows observed Gaussian crime fields around real POIs.
            </p>

            {cargandoHistorico && (
              <p style={hintText}>Loading historical Gaussian fields...</p>
            )}
          </PanelSection>
        )}

        <PanelSection title="Visualization" icon={Layers}>
          <Select value={mapaBase} onChange={(e) => setMapaBase(e.target.value)}>
            <option value="light">Light urban map</option>
            <option value="voyager">Detailed urban map</option>
            <option value="hybrid">Satellite map</option>
            <option value="dark">Dark map</option>
          </Select>

          <label style={checkRow}>
            <input
              type="checkbox"
              checked={mostrarPois}
              onChange={(e) => setMostrarPois(e.target.checked)}
            />
            Show real POIs
          </label>

          <label style={checkRow}>
            <input
              type="checkbox"
              checked={soloCategoriaActiva}
              onChange={(e) => setSoloCategoriaActiva(e.target.checked)}
            />
            Dim inactive categories
          </label>
        </PanelSection>

        {vistaActiva === 'simulador' && ultimoPunto && resultadoUltimoActivo && (
          <div style={resultCard}>
            <div style={resultHeader}>
              <Crosshair size={16} />
              <span>Latest simulation</span>
            </div>

            <ComparacionCategorias
              resultados={ultimoPunto.porCategoria}
              categoriaActiva={categoriaSeleccionada}
              onSelect={setCategoriaSeleccionada}
            />

            <div style={{ height: 12 }} />

            <div style={metricGrid}>
              <Metric
                label="Active category"
                value={CATEGORIAS[categoriaSeleccionada]?.short}
              />

              <Metric
                label="Model"
                value={MODELOS[ultimoPunto.modelo]}
              />

              <Metric
                label="Intensity μ"
                value={resultadoUltimoActivo.mu}
                color={colorUltimoActivo}
              />

              <Metric
                label="Dispersion σ"
                value={`${resultadoUltimoActivo.sigma} m`}
              />

              <Metric
                label="Visual radius"
                value={
                  Number(resultadoUltimoActivo.mu) > 0.0001
                    ? `${resultadoUltimoActivo.radio_visual} m`
                    : 'No field'
                }
              />

              <Metric
                label="Relative intensity"
                value={`${getResultadoPercentil(resultadoUltimoActivo).toFixed(0)} / 100`}
                color={colorUltimoActivo}
              />
            </div>

            {ultimoPunto.modelo === 'gnn' && resultadoUltimoActivo.contexto_gnn && (
              <div style={contextBox}>
                <div style={contextTitle}>Spatial-temporal context</div>

                <div style={contextGrid}>
                  <Metric
                    label="Historical μ"
                    value={resultadoUltimoActivo.contexto_gnn.base_mu ?? '-'}
                  />

                  <Metric
                    label="Raw model μ"
                    value={resultadoUltimoActivo.contexto_gnn.raw_model_mu ?? '-'}
                  />

                  <Metric
                    label="Final μ"
                    value={
                      resultadoUltimoActivo.contexto_gnn.final_mu ??
                      resultadoUltimoActivo.mu
                    }
                    color={colorUltimoActivo}
                  />

                  <Metric
                    label="Context POIs"
                    value={
                      resultadoUltimoActivo.contexto_gnn.n_context_neighbors ?? '-'
                    }
                  />

                  <Metric
                    label="Graph edges"
                    value={resultadoUltimoActivo.contexto_gnn.edge_count ?? '-'}
                  />

                  <Metric
                    label="Window"
                    value={
                      resultadoUltimoActivo.contexto_gnn.window_years
                        ? resultadoUltimoActivo.contexto_gnn.window_years.join(', ')
                        : '-'
                    }
                  />
                </div>
              </div>
            )}

            <p style={resultNote}>
              Same coordinate evaluated under the four POI categories. The
              dropdown only changes the active lens; model/year changes
              recalculate the four predictions.
            </p>
          </div>
        )}

        <div style={legendCard}>
          <div style={legendTitle}>Relative intensity</div>

          <div
            style={{
              height: 10,
              borderRadius: 999,
              background:
                'linear-gradient(90deg,#22c55e 0%,#f59e0b 50%,#ef4444 100%)',
              marginBottom: 9,
            }}
          />

          <div style={legendScaleRow}>
            <span>Low</span>
            <span>Medium</span>
            <span>High</span>
          </div>

          <p style={legendNote}>
            Colors use a continuous percentile scale. The comparison panel shows
            category-relative intensity for the same point.
          </p>
        </div>

        <div style={legendCard}>
          <div style={legendTitle}>Loaded real POIs</div>

          {Object.entries(CATEGORIAS).map(([key, cfg]) => {
            const Icon = cfg.icon;

            return (
              <div key={key} style={poiLegendRow}>
                <Icon size={15} color={cfg.color} />
                <span style={{ color: cfg.color }}>{cfg.label}</span>
                <span style={countBadge}>{conteoPorCategoria[key] || 0}</span>
              </div>
            );
          })}
        </div>

        {vistaActiva === 'simulador' && (
          <button onClick={limpiarSimulacion} style={clearButton}>
            <Trash2 size={16} />
            Clear simulation
          </button>
        )}
      </aside>

      <main style={mapArea}>
        <MapContainer
          center={posicionInicial}
          zoom={14}
          style={{ height: '100%', width: '100%' }}
        >
          {mapaBase === 'light' && (
            <TileLayer
              url="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"
              attribution="&copy; OpenStreetMap, &copy; CARTO"
            />
          )}

          {mapaBase === 'voyager' && (
            <TileLayer
              url="https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png"
              attribution="&copy; OpenStreetMap, &copy; CARTO"
            />
          )}

          {mapaBase === 'hybrid' && (
            <TileLayer
              url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
              attribution="Tiles &copy; Esri"
            />
          )}

          {mapaBase === 'dark' && (
            <TileLayer
              url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
              attribution="&copy; OpenStreetMap, &copy; CARTO"
            />
          )}

          {vistaActiva === 'simulador' && (
            <ClicMapa onMapClick={handleMapClick} />
          )}

          <Pane name="pois-reales" style={{ zIndex: 480 }}>
            {poisVisibles.map((poi, idx) => {
              const cfg = CATEGORIAS[poi.categoria] || CATEGORIAS.bares;
              const activa = poi.categoria === categoriaSeleccionada;
              const atenuada = soloCategoriaActiva && !activa;

              return (
                <CircleMarker
                  key={`poi-${idx}`}
                  center={[poi.lat, poi.lon]}
                  radius={activa ? 4.8 : 2.8}
                  pathOptions={{
                    color: '#ffffff',
                    fillColor: cfg.color,
                    fillOpacity: atenuada ? 0.12 : activa ? 0.9 : 0.38,
                    weight: activa ? 1.4 : 0.6,
                    opacity: atenuada ? 0.25 : 0.8,
                  }}
                >
                  <Tooltip direction="top" offset={[0, -4]}>
                    <div style={{ minWidth: 130 }}>
                      <strong>{cfg.label}</strong>
                      <br />
                      <span>{poi.nombre}</span>
                    </div>
                  </Tooltip>
                </CircleMarker>
              );
            })}
          </Pane>

          {vistaActiva === 'simulador' && (
            <>
              <Pane name="simulacion-campanas" style={{ zIndex: 610 }}>
                {puntos.map((punto) => (
                  <React.Fragment key={`fields-${punto.renderKey || punto.id}`}>
                    {CATEGORIAS_ORDEN.map((cat) => {
                      const r = punto.porCategoria?.[cat];

                      if (!r || Number(r.mu) <= 0.0001) return null;

                      const activa = cat === categoriaSeleccionada;
                      const color = getResultadoColor(r);

                      return (
                        <Circle
                          key={`${punto.id}-${cat}`}
                          center={[punto.lat, punto.lon]}
                          radius={getResultadoRadio(r)}
                          interactive={false}
                          bubblingMouseEvents={false}
                          pathOptions={{
                            color,
                            fillColor: color,
                            fillOpacity: activa ? 0.26 : 0,
                            weight: activa ? 2.8 : 1.2,
                            opacity: activa
                              ? 0.88
                              : soloCategoriaActiva
                                ? 0.18
                                : 0.48,
                            dashArray: activa ? undefined : '4 4',
                          }}
                        />
                      );
                    })}
                  </React.Fragment>
                ))}
              </Pane>

              <Pane name="simulacion-marcadores" style={{ zIndex: 780 }}>
                {puntos.map((punto) => {
                  const resultadoActivo =
                    punto.porCategoria?.[categoriaSeleccionada] || null;

                  const colorActivo = getResultadoColor(resultadoActivo);

                  return (
                    <Marker
                      key={`marker-${punto.renderKey || punto.id}`}
                      position={[punto.lat, punto.lon]}
                      zIndexOffset={1000}
                      icon={getPoiIcon(
                        categoriaSeleccionada,
                        punto.id === puntoActivoId ? '#2563eb' : colorActivo,
                        true
                      )}
                      eventHandlers={{
                        click: () => {
                          setPuntoActivoId(punto.id);
                          setUltimoPunto(punto);
                        },
                      }}
                    >
                      <Popup
                        minWidth={340}
                        maxWidth={340}
                        autoPan
                        keepInView
                        autoPanPadding={[80, 80]}
                        closeButton={false}
                      >
                        <PopupContent
                          punto={punto}
                          categoriaActiva={categoriaSeleccionada}
                          onSelectCategoria={setCategoriaSeleccionada}
                        />
                      </Popup>
                    </Marker>
                  );
                })}
              </Pane>
            </>
          )}

          {vistaActiva === 'historico' && (
            <Pane name="campanas-historicas" style={{ zIndex: 560 }}>
              {campanasHistoricas.map((item) => {
                const color = getHistoricalColorContinuo(item.mu, escalaHistorica);
                const radio = Number(
                  item.radio_visual || item.sigma_visual * 3 || 60
                );
                const mu = Number(item.mu || 0);

                const intensidad = Math.min(
                  mu / Math.max(escalaHistorica.p66 || escalaHistorica.mu_hi || 1, 1),
                  1
                );

                const fillOpacity =
                  mu > 0.0001 ? 0.14 + intensidad * 0.36 : 0.04;

                return (
                  <React.Fragment
                    key={`hist-${item.categoria}-${item.year}-${item.poi_id}`}
                  >
                    <Circle
                      center={[item.lat, item.lon]}
                      radius={radio}
                      pathOptions={{
                        color,
                        fillColor: color,
                        fillOpacity,
                        weight: 1.8,
                        opacity: 0.85,
                      }}
                    />

                    <CircleMarker
                      center={[item.lat, item.lon]}
                      radius={4}
                      pathOptions={{
                        color: '#ffffff',
                        fillColor: color,
                        fillOpacity: 0.95,
                        weight: 1,
                      }}
                    >
                      <Tooltip direction="top" offset={[0, -4]}>
                        <div style={{ minWidth: 150 }}>
                          <strong>{CATEGORIAS[item.categoria]?.label}</strong>
                          <br />
                          <span>{item.name}</span>
                          <br />
                          <span>Year: {item.year}</span>
                          <br />
                          <span>μ: {item.mu}</span>
                          <br />
                          <span>σ: {item.sigma} m</span>
                        </div>
                      </Tooltip>
                    </CircleMarker>
                  </React.Fragment>
                );
              })}
            </Pane>
          )}
        </MapContainer>

        {vistaActiva === 'simulador' && ultimoPunto && (
          <div style={floatingComparisonPanel}>
            <div style={floatingPanelHeader}>
              <div>
                <div style={floatingPanelTitle}>Same-point comparison</div>
                <div style={floatingPanelSubtitle}>
                  {MODELOS[ultimoPunto.modelo]} · {ultimoPunto.anio}
                </div>
              </div>

              <button
                type="button"
                onClick={() => setUltimoPunto(null)}
                style={floatingCloseButton}
              >
                ×
              </button>
            </div>

            <ComparacionCategorias
              resultados={ultimoPunto.porCategoria}
              categoriaActiva={categoriaSeleccionada}
              onSelect={setCategoriaSeleccionada}
            />
          </div>
        )}
      </main>
    </div>
  );
}

function PopupContent({ punto, categoriaActiva, onSelectCategoria }) {
  const resultadoActivo =
    punto.porCategoria?.[categoriaActiva] || null;

  if (!resultadoActivo) return null;

  const cfg = CATEGORIAS[categoriaActiva] || CATEGORIAS.bares;
  const Icon = cfg.icon;
  const colorActivo = getResultadoColor(resultadoActivo);
  const nivelActivo = resultadoActivo.nivel_riesgo || resultadoActivo.nivel || 'bajo';

  return (
    <div style={popupBox}>
      <div style={popupHeader}>
        <div style={{ ...popupIconBox, borderColor: colorActivo }}>
          <Icon size={18} />
        </div>

        <div>
          <div style={popupTitle}>{cfg.label}</div>
          <div style={popupSubtitle}>
            {MODELOS[punto.modelo]} · {punto.anio}
          </div>
        </div>
      </div>

      <div style={{ ...riskBadge, background: colorActivo }}>
        Relative intensity {getResultadoPercentil(resultadoActivo).toFixed(0)} / 100
      </div>

      <div style={popupMetrics}>
        <PopupMetric
          label="Intensity μ"
          value={resultadoActivo.mu}
          color={colorActivo}
        />

        <PopupMetric
          label="Dispersion σ"
          value={`${resultadoActivo.sigma} m`}
        />

        <PopupMetric
          label="Visual radius"
          value={
            Number(resultadoActivo.mu) > 0.0001
              ? `${resultadoActivo.radio_visual} m`
              : 'Sin campana'
          }
        />

        <PopupMetric
          label="Level"
          value={RIESGO[nivelActivo]?.txt || nivelActivo}
          color={colorActivo}
        />
      </div>

      <div style={{ marginTop: 10 }}>
        <ComparacionCategorias
          resultados={punto.porCategoria}
          categoriaActiva={categoriaActiva}
          onSelect={onSelectCategoria}
          compact
        />
      </div>

      {punto.modelo === 'gnn' && resultadoActivo.contexto_gnn && (
        <div style={methodBox}>
          <Info size={14} />
          <span>
            Historical μ: {resultadoActivo.contexto_gnn.base_mu ?? '-'} · Raw μ:{' '}
            {resultadoActivo.contexto_gnn.raw_model_mu ?? '-'} · Context POIs:{' '}
            {resultadoActivo.contexto_gnn.n_context_neighbors ?? '-'}
          </span>
        </div>
      )}

      <div style={methodBox}>
        <Info size={14} />
        <span>
          Same coordinate evaluated under four POI categories. The selected
          category only changes the active visual lens.
        </span>
      </div>

      <NearbyPois pois={punto.poisCercanos || []} />
    </div>
  );
}

function NearbyPois({ pois }) {
  if (!pois.length) {
    return (
      <div style={nearbyBox}>
        <div style={nearbyTitle}>
          <MapPin size={14} />
          Nearby POIs ≤450 m
        </div>
        <p style={emptyNearby}>
          No nearby POIs were found within the evaluated radius.
        </p>
      </div>
    );
  }

  return (
    <div style={nearbyBox}>
      <div style={nearbyTitle}>
        <MapPin size={14} />
        Nearby POIs ≤450 m
      </div>

      <div style={nearbyList}>
        {pois.slice(0, 7).map((p, idx) => {
          const cfg = CATEGORIAS[p.categoria] || CATEGORIAS.bares;
          const Icon = cfg.icon;

          return (
            <div key={idx} style={nearbyItem}>
              <div style={nearbyLeft}>
                <Icon size={14} color={cfg.color} />
                <div>
                  <div style={nearbyName}>{p.nombre}</div>
                  <div style={nearbyCat}>{cfg.label}</div>
                </div>
              </div>

              <span style={nearbyDistance}>{p.dist_m} m</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function PanelSection({ title, icon: Icon, children }) {
  return (
    <section style={section}>
      <div style={sectionTitle}>
        <Icon size={15} />
        <span>{title}</span>
      </div>
      {children}
    </section>
  );
}

function Select({ value, onChange, children }) {
  return (
    <select value={value} onChange={onChange} style={selectStyle}>
      {children}
    </select>
  );
}

function Metric({ label, value, color }) {
  return (
    <div style={metricItem}>
      <span style={metricLabel}>{label}</span>
      <strong style={{ ...metricValue, color: color || '#f8fafc' }}>
        {value}
      </strong>
    </div>
  );
}

function PopupMetric({ label, value, color }) {
  return (
    <div style={popupMetricRow}>
      <span>{label}</span>
      <strong style={{ color: color || '#111827' }}>{value}</strong>
    </div>
  );
}

// ===================== ESTILOS =====================

const layout = {
  display: 'flex',
  height: '100vh',
  fontFamily: 'Inter, Segoe UI, Arial, sans-serif',
  background: '#020617',
};

const sidebar = {
  width: 370,
  background: '#0f172a',
  color: '#e5e7eb',
  padding: 22,
  display: 'flex',
  flexDirection: 'column',
  gap: 16,
  zIndex: 1000,
  boxShadow: '8px 0 24px rgba(15,23,42,.35)',
  overflowY: 'auto',
  borderRight: '1px solid rgba(148,163,184,.18)',
};

const headerBlock = {
  borderBottom: '1px solid rgba(148,163,184,.22)',
  paddingBottom: 16,
};

const title = {
  margin: 0,
  fontSize: 21,
  lineHeight: 1.2,
  color: '#f8fafc',
  fontWeight: 800,
};

const subtitle = {
  margin: '9px 0 0',
  color: '#94a3b8',
  fontSize: 12,
  lineHeight: 1.45,
};

const section = {
  display: 'flex',
  flexDirection: 'column',
  gap: 8,
};

const sectionTitle = {
  display: 'flex',
  alignItems: 'center',
  gap: 8,
  color: '#93c5fd',
  fontSize: 11,
  fontWeight: 800,
  textTransform: 'uppercase',
  letterSpacing: '.06em',
};

const selectStyle = {
  width: '100%',
  padding: '11px 12px',
  borderRadius: 10,
  border: '1px solid rgba(148,163,184,.28)',
  background: '#182235',
  color: '#f8fafc',
  outline: 'none',
  fontSize: 13,
};

const hintText = {
  margin: 0,
  color: '#94a3b8',
  fontSize: 11,
  lineHeight: 1.4,
};

const yearHeaderRow = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 10,
};

const yearLarge = {
  fontSize: 24,
  lineHeight: 1,
  color: '#f8fafc',
  fontWeight: 900,
  letterSpacing: '-0.02em',
};

const forecastPill = {
  fontSize: 10,
  fontWeight: 800,
  border: '1px solid',
  borderRadius: 999,
  padding: '4px 8px',
  whiteSpace: 'nowrap',
};

const yearSlider = {
  width: '100%',
  marginTop: 8,
  accentColor: '#2563eb',
};

const yearTicks = {
  display: 'flex',
  justifyContent: 'space-between',
  gap: 4,
  marginTop: 4,
};

const yearTickButton = {
  border: 'none',
  borderRadius: 6,
  padding: '3px 5px',
  fontSize: 10,
  fontWeight: 700,
  cursor: 'pointer',
};

const confidenceLine = {
  marginTop: 6,
  fontSize: 11,
  fontWeight: 700,
};

const checkRow = {
  display: 'flex',
  alignItems: 'center',
  gap: 8,
  fontSize: 12,
  color: '#d1d5db',
  cursor: 'pointer',
};

const resultCard = {
  background: 'linear-gradient(180deg, #1e293b 0%, #111827 100%)',
  border: '1px solid rgba(148,163,184,.22)',
  borderRadius: 16,
  padding: 15,
  boxShadow: '0 10px 24px rgba(2,6,23,.18)',
};

const resultHeader = {
  display: 'flex',
  alignItems: 'center',
  gap: 8,
  color: '#f8fafc',
  fontWeight: 800,
  marginBottom: 12,
};

const metricGrid = {
  display: 'grid',
  gridTemplateColumns: '1fr 1fr',
  gap: 10,
};

const metricItem = {
  background: 'rgba(15,23,42,.82)',
  border: '1px solid rgba(148,163,184,.08)',
  borderRadius: 10,
  padding: 10,
};

const metricLabel = {
  display: 'block',
  color: '#9ca3af',
  fontSize: 10,
  marginBottom: 4,
};

const metricValue = {
  fontSize: 13,
};

const resultNote = {
  margin: '12px 0 0',
  color: '#9ca3af',
  fontSize: 11,
  lineHeight: 1.45,
};

const legendCard = {
  background: '#182235',
  border: '1px solid rgba(148,163,184,.18)',
  borderRadius: 16,
  padding: 14,
};

const legendTitle = {
  color: '#f8fafc',
  fontSize: 12,
  fontWeight: 800,
  textTransform: 'uppercase',
  marginBottom: 10,
};

const legendScaleRow = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  fontSize: 10,
  color: '#cbd5e1',
  fontWeight: 700,
};

const legendNote = {
  margin: '8px 0 0',
  color: '#9ca3af',
  fontSize: 10,
  lineHeight: 1.4,
};

const poiLegendRow = {
  display: 'grid',
  gridTemplateColumns: '18px 1fr auto',
  alignItems: 'center',
  gap: 7,
  fontSize: 12,
  marginBottom: 7,
};

const countBadge = {
  color: '#cbd5e1',
  background: '#0f172a',
  padding: '2px 6px',
  borderRadius: 999,
  fontSize: 10,
};

const clearButton = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  gap: 8,
  background: '#dc2626',
  color: '#fff',
  padding: 12,
  border: 'none',
  borderRadius: 12,
  cursor: 'pointer',
  fontWeight: 800,
  marginTop: 'auto',
};

const mapArea = {
  flex: 1,
  position: 'relative',
};

const popupBox = {
  width: 318,
  maxHeight: 460,
  overflowY: 'auto',
  color: '#111827',
};

const popupHeader = {
  display: 'flex',
  alignItems: 'center',
  gap: 10,
  marginBottom: 10,
};

const popupIconBox = {
  width: 34,
  height: 34,
  borderRadius: '50%',
  border: '3px solid',
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  background: '#fff',
};

const popupTitle = {
  fontWeight: 800,
  fontSize: 14,
};

const popupSubtitle = {
  color: '#6b7280',
  fontSize: 11,
  marginTop: 2,
};

const riskBadge = {
  color: '#fff',
  borderRadius: 8,
  padding: '6px 8px',
  fontWeight: 800,
  textAlign: 'center',
  marginBottom: 10,
  fontSize: 12,
};

const popupMetrics = {
  border: '1px solid #e5e7eb',
  borderRadius: 10,
  overflow: 'hidden',
  width: '100%',
};

const popupMetricRow = {
  display: 'flex',
  justifyContent: 'space-between',
  gap: 12,
  padding: '7px 9px',
  fontSize: 12,
  borderBottom: '1px solid #f1f5f9',
};

const methodBox = {
  display: 'flex',
  alignItems: 'center',
  gap: 7,
  background: '#f8fafc',
  border: '1px solid #e5e7eb',
  borderRadius: 9,
  padding: 8,
  marginTop: 10,
  color: '#475569',
  fontSize: 11,
  lineHeight: 1.35,
};

const nearbyBox = {
  marginTop: 10,
  borderTop: '1px solid #e5e7eb',
  paddingTop: 9,
};

const nearbyTitle = {
  display: 'flex',
  alignItems: 'center',
  gap: 6,
  fontSize: 12,
  fontWeight: 800,
  color: '#374151',
  marginBottom: 8,
};

const nearbyList = {
  display: 'flex',
  flexDirection: 'column',
  gap: 7,
};

const nearbyItem = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 10,
  background: '#f9fafb',
  borderRadius: 8,
  padding: '7px 8px',
};

const nearbyLeft = {
  display: 'flex',
  alignItems: 'center',
  gap: 8,
  minWidth: 0,
};

const nearbyName = {
  fontSize: 11,
  fontWeight: 700,
  color: '#111827',
  maxWidth: 165,
  whiteSpace: 'nowrap',
  overflow: 'hidden',
  textOverflow: 'ellipsis',
};

const nearbyCat = {
  fontSize: 10,
  color: '#6b7280',
};

const nearbyDistance = {
  fontSize: 10,
  color: '#475569',
  background: '#e5e7eb',
  borderRadius: 999,
  padding: '3px 6px',
  whiteSpace: 'nowrap',
};

const emptyNearby = {
  margin: 0,
  color: '#6b7280',
  fontSize: 11,
};

const modeToggle = {
  display: 'grid',
  gridTemplateColumns: '1fr 1fr',
  gap: 8,
};

const modeButton = {
  border: '1px solid rgba(148,163,184,.25)',
  background: '#182235',
  color: '#94a3b8',
  borderRadius: 10,
  padding: '9px 8px',
  cursor: 'pointer',
  fontSize: 11,
  fontWeight: 800,
};

const modeButtonActive = {
  background: '#2563eb',
  borderColor: '#60a5fa',
  color: '#ffffff',
};

const tabContainer = {
  display: 'grid',
  gridTemplateColumns: '1fr 1fr',
  gap: 8,
  marginTop: 14,
};

const tabButton = {
  border: '1px solid rgba(148,163,184,.25)',
  background: 'rgba(15,23,42,.55)',
  color: '#94a3b8',
  borderRadius: 12,
  padding: '9px 10px',
  fontSize: 12,
  fontWeight: 700,
  cursor: 'pointer',
};

const tabButtonActive = {
  background: '#2563eb',
  color: '#f8fafc',
  borderColor: '#60a5fa',
};

const contextBox = {
  marginTop: 14,
  padding: 12,
  borderRadius: 14,
  background: 'rgba(15,23,42,.55)',
  border: '1px solid rgba(148,163,184,.18)',
};

const contextTitle = {
  fontSize: 12,
  fontWeight: 800,
  color: '#bfdbfe',
  marginBottom: 10,
  textTransform: 'uppercase',
  letterSpacing: '.06em',
};

const contextGrid = {
  display: 'grid',
  gridTemplateColumns: '1fr 1fr',
  gap: 8,
};
const floatingComparisonPanel = {
  position: 'absolute',
  top: 18,
  right: 18,
  width: 360,
  maxHeight: 'calc(100vh - 36px)',
  overflowY: 'auto',
  background: 'rgba(15,23,42,.94)',
  border: '1px solid rgba(148,163,184,.28)',
  borderRadius: 16,
  padding: 14,
  zIndex: 1200,
  boxShadow: '0 16px 40px rgba(2,6,23,.38)',
  backdropFilter: 'blur(8px)',
};

const floatingPanelHeader = {
  display: 'flex',
  alignItems: 'flex-start',
  justifyContent: 'space-between',
  gap: 12,
  marginBottom: 12,
};

const floatingPanelTitle = {
  color: '#f8fafc',
  fontSize: 13,
  fontWeight: 900,
};

const floatingPanelSubtitle = {
  color: '#94a3b8',
  fontSize: 11,
  marginTop: 3,
};

const floatingCloseButton = {
  width: 26,
  height: 26,
  borderRadius: 999,
  border: '1px solid rgba(148,163,184,.25)',
  background: 'rgba(15,23,42,.85)',
  color: '#e5e7eb',
  cursor: 'pointer',
  fontSize: 18,
  lineHeight: 1,
};

export default App;