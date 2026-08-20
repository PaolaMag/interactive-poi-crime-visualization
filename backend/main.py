"""
API de Predicción Criminal Multi-POI — San Francisco
====================================================

Backend para interfaz de simulación urbana.

Endpoints usados por el frontend:
  GET  /estado
  GET  /pois_referencia
  POST /comparar_punto

Funcionalidad:
- Carga POIs reales desde GeoJSON.
- Simula un POI nuevo al hacer click en el mapa.
- Predice intensidad μ y dispersión σ usando GNN, XGBoost o SVR.
- Devuelve POIs cercanos para explicar el contexto urbano del punto.
- Usa fallback con predicciones precalculadas si no están los datos crudos.

Ejecutar:
  uvicorn main:app --reload --port 8000

Archivos esperados:
  sf_crimes_full_clean_2018_2025.geojson
  pois_sf_bares.geojson
  pois_sf_salud.geojson
  pois_sf_educacion.geojson
  pois_sf_policia.geojson

Modelos esperados en MODEL_DIR:
  best_model_gnn_<categoria>.pt
  stgnn_normalization_metadata_<categoria>.joblib
  pipeline_xgb_mu_<categoria>.joblib
  pipeline_xgb_sigma_<categoria>.joblib
  pipeline_svr_mu_<categoria>.joblib
  pipeline_svr_sigma_<categoria>.joblib
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import os
import glob
import re
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.neighbors import BallTree


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

CATEGORIAS = ["bares", "salud", "educacion", "policia"]
MODELOS_DISPONIBLES = ["gnn", "xgboost", "svr"]

ANIO_BASE = 2025

CRIMES_PATH = os.environ.get(
    "CRIMES_PATH",
    "sf_crimes_full_clean_2018_2025.geojson"
)
HISTORICAL_GAUSSIAN_CSV = os.environ.get(
    "HISTORICAL_GAUSSIAN_CSV",
    "gaussian_history_all.csv"
)

# Usa la carpeta donde tienes tus .pt y .joblib.
# Si tus modelos están en "modelos_exportados", cambia aquí.
MODEL_DIR = os.environ.get("MODEL_DIR", "modelos_v2")

# Fallback opcional si tienes CSV antiguo de referencia.
CSV_POIS = "pois_referencia.csv"

# Colores de riesgo usados también por el frontend.
COLOR_VERDE = "#22c55e"
COLOR_AMARILLO = "#f59e0b"
COLOR_ROJO = "#ef4444"

UMBRALES_FALLBACK = {
    "p33": 1500.0,
    "p66": 3500.0,
}

# Métricas que se muestran opcionalmente en la respuesta.
METRICAS_MODELOS = {
    "bares": {
        "gnn": {"mu_r2": 0.922, "sigma_r2": 0.993},
        "xgboost": {"mu_r2": 0.859, "sigma_r2": 0.941},
        "svr": {"mu_r2": 0.677, "sigma_r2": 0.877},
    },
    "salud": {
        "gnn": {"mu_r2": 0.908, "sigma_r2": 0.993},
        "xgboost": {"mu_r2": 0.908, "sigma_r2": 0.908},
        "svr": {"mu_r2": 0.468, "sigma_r2": 0.649},
    },
    "educacion": {
        "gnn": {"mu_r2": 0.792, "sigma_r2": 0.954},
        "xgboost": {"mu_r2": 0.658, "sigma_r2": 0.703},
        "svr": {"mu_r2": 0.607, "sigma_r2": 0.699},
    },
    "policia": {
        "gnn": {"mu_r2": 0.884, "sigma_r2": 0.995},
        "xgboost": {"mu_r2": 0.801, "sigma_r2": 0.659},
        "svr": {"mu_r2": 0.260, "sigma_r2": 0.698},
    },
}

USE_CATEGORY_HISTORICAL_CONTEXT = True

CATEGORY_CONTEXT_YEAR = 2024
CATEGORY_CONTEXT_RADIUS_M = 1200.0
CATEGORY_CONTEXT_BANDWIDTH_M = 600.0

CATEGORY_MODEL_WEIGHT = 0.35
CATEGORY_CONTEXT_WEIGHT = 0.65


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(title="API Simulación Criminal Multi-POI SF")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# ESTADO GLOBAL
# ============================================================

simulador = None
modo_real = False

umbrales_riesgo_global = {}

UMBRALES_GLOBALES_FALLBACK = {
    "p33": 25.0,
    "p66": 75.0,
}

umbrales_riesgo: Dict[Any, Dict[str, float]] = {}
pois_referencia_cache: List[Dict[str, Any]] = []

# Fallback: (categoria, modelo, anio) -> BallTree + valores
indices_fallback: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
gaussian_history_cache: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
gaussian_history_scales: Dict[str, Dict[str, float]] = {}
umbrales_log: Dict[Any, Tuple[float, float]] = {}

# ============================================================
# SCHEMAS
# ============================================================

class ConsultaMapa(BaseModel):
    lat: float
    lon: float
    modelo: str
    anio: int
    categoria: str


class ConsultaComparativa(BaseModel):
    lat: float
    lon: float
    modelo: str
    anio: int

# ============================================================
# VALIDACIONES
# ============================================================

def validar_categoria(categoria: str) -> str:
    categoria = categoria.lower().strip()

    if categoria not in CATEGORIAS:
        raise ValueError(
            f"Categoría no válida: {categoria}. "
            f"Opciones válidas: {CATEGORIAS}"
        )

    return categoria


def validar_modelo(modelo: str) -> str:
    modelo = modelo.lower().strip()

    if modelo not in MODELOS_DISPONIBLES:
        raise ValueError(
            f"Modelo no válido: {modelo}. "
            f"Opciones válidas: {MODELOS_DISPONIBLES}"
        )

    return modelo


# ============================================================
# CARGA DEL SIMULADOR REAL
# ============================================================
def _precalentar_modelos_tabulares() -> None:
    """
    Precarga XGBoost y SVR para evitar que el primer cambio de modelo
    congele la interfaz durante la demo.
    """

    if not modo_real or simulador is None:
        print("[INFO] No se precalientan modelos tabulares porque modo_real=False.")
        return

    for modelo in ["xgboost", "svr"]:
        for categoria in CATEGORIAS:
            try:
                print(
                    f"[WARMUP TABULAR] Cargando {modelo}/{categoria}...",
                    flush=True,
                )

                simulador._cargar_tabular(
                    categoria=categoria,
                    modelo=modelo,
                )

                print(
                    f"[WARMUP TABULAR] OK {modelo}/{categoria}",
                    flush=True,
                )

            except Exception as e:
                print(
                    f"[WARN WARMUP TABULAR] Falló {modelo}/{categoria}: {e}",
                    flush=True,
                )
def _intentar_cargar_simulador() -> None:
    """
    Intenta activar el modo real usando:
    - histórico de crímenes
    - GeoJSON de POIs
    - modelos entrenados
    """

    global simulador, modo_real

    pois_paths = {
        categoria: f"pois_sf_{categoria}.geojson"
        for categoria in CATEGORIAS
        if os.path.exists(f"pois_sf_{categoria}.geojson")
    }

    if not os.path.exists(CRIMES_PATH):
        print(f"[INFO] No existe {CRIMES_PATH}. Se usará modo fallback.")
        return

    if not pois_paths:
        print("[INFO] No se encontraron GeoJSON de POIs. Se usará modo fallback.")
        return

    try:
        from simulador_poi import SimuladorPOI

        simulador = SimuladorPOI(
            crimes_path=CRIMES_PATH,
            pois_paths=pois_paths,
            model_dir=MODEL_DIR,
        )

        modo_real = True
        print("[OK] MODO SIMULACIÓN REAL ACTIVO.")

    except Exception as e:
        modo_real = False
        simulador = None
        print(f"[WARN] No se pudo iniciar el simulador real: {e}")
        print("[INFO] Se usará modo fallback si existen predicciones precalculadas.")


# ============================================================
# CARGA DE POIS REALES DESDE GEOJSON
# ============================================================

def _obtener_nombre_poi(row: pd.Series, categoria: str) -> str:
    """
    Intenta obtener un nombre legible desde diferentes columnas posibles.
    """

    posibles_columnas = [
        "name",
        "nombre",
        "amenity",
        "operator",
        "brand",
        "official_name",
        "short_name",
    ]

    for col in posibles_columnas:
        if col in row and pd.notna(row[col]) and str(row[col]).strip():
            return str(row[col]).strip()

    return categoria.capitalize()


def _cargar_pois_referencia_geojson() -> None:
    """
    Carga POIs desde:
      pois_sf_bares.geojson
      pois_sf_salud.geojson
      pois_sf_educacion.geojson
      pois_sf_policia.geojson

    El frontend consume esta lista para pintar los puntos reales en el mapa.
    """

    global pois_referencia_cache

    pois_referencia_cache = []

    for categoria in CATEGORIAS:
        path = f"pois_sf_{categoria}.geojson"

        if not os.path.exists(path):
            print(f"[WARN] No existe {path}. No se cargan POIs de {categoria}.")
            continue

        try:
            gdf = gpd.read_file(path)

            if gdf.empty:
                print(f"[WARN] {path} está vacío.")
                continue

            if gdf.crs is None:
                gdf = gdf.set_crs("EPSG:4326")
            else:
                gdf = gdf.to_crs("EPSG:4326")

            cargados = 0

            for _, row in gdf.iterrows():
                geom = row.geometry

                if geom is None or geom.is_empty:
                    continue

                if geom.geom_type == "Point":
                    lon, lat = geom.x, geom.y
                else:
                    centroide = geom.centroid
                    lon, lat = centroide.x, centroide.y

                nombre = _obtener_nombre_poi(row, categoria)

                pois_referencia_cache.append({
                    "lat": float(lat),
                    "lon": float(lon),
                    "categoria": categoria,
                    "nombre": nombre,
                })

                cargados += 1

            print(f"[OK] POIs {categoria}: {cargados} cargados desde {path}.")

        except Exception as e:
            print(f"[WARN] Error cargando {path}: {e}")

    # Respaldo opcional: si no hay GeoJSON, intenta CSV.
    if not pois_referencia_cache and os.path.exists(CSV_POIS):
        try:
            dfp = pd.read_csv(CSV_POIS).dropna(subset=["lat", "lon"])

            for _, r in dfp.iterrows():
                categoria = str(r.get("categoria", "")).lower().strip()

                if categoria not in CATEGORIAS:
                    continue

                pois_referencia_cache.append({
                    "lat": float(r["lat"]),
                    "lon": float(r["lon"]),
                    "categoria": categoria,
                    "nombre": str(r.get("nombre", categoria)),
                })

            print(f"[OK] POIs cargados desde CSV: {len(pois_referencia_cache)}")

        except Exception as e:
            print(f"[WARN] No se pudo cargar {CSV_POIS}: {e}")


# ============================================================
# FALLBACK CON PREDICCIONES PRECALCULADAS
# ============================================================

def _cargar_fallback_y_umbrales() -> None:
    """
    Carga archivos tipo:
      predicciones_2025.csv
      predicciones_2026.csv

    Columnas esperadas:
      lat, lon, mu, sigma, categoria, modelo, nombre, anio
    """

    frames = []

    for path in sorted(glob.glob("predicciones_*.csv")):
        m = re.search(r"predicciones_(\d{4})\.csv", path)

        if not m:
            continue

        try:
            df = pd.read_csv(path).dropna(subset=["lat", "lon", "mu"])
        except Exception as e:
            print(f"[WARN] No se pudo leer {path}: {e}")
            continue

        anio_archivo = int(m.group(1))

        if "anio" not in df.columns:
            df["anio"] = anio_archivo

        if "modelo" not in df.columns:
            df["modelo"] = "gnn"

        if "sigma" not in df.columns:
            df["sigma"] = 80.0

        if "categoria" not in df.columns:
            print(f"[WARN] {path} no tiene columna categoria. Se omite.")
            continue

        if "nombre" not in df.columns:
            df["nombre"] = df["categoria"].astype(str)

        df["categoria"] = df["categoria"].astype(str).str.lower().str.strip()
        df["modelo"] = df["modelo"].astype(str).str.lower().str.strip()

        df = df[df["categoria"].isin(CATEGORIAS)]
        df = df[df["modelo"].isin(MODELOS_DISPONIBLES)]

        if not df.empty:
            frames.append(df)

    if not frames:
        print("[INFO] No se encontraron predicciones fallback.")
        return

    full = pd.concat(frames, ignore_index=True)

    for (categoria, modelo, anio), g in full.groupby(["categoria", "modelo", "anio"]):
        coords = np.radians(g[["lat", "lon"]].values)

        indices_fallback[(categoria, modelo, int(anio))] = {
            "tree": BallTree(coords, metric="haversine"),
            "mu": g["mu"].values.astype(float),
            "sigma": g["sigma"].values.astype(float),
            "nombre": g["nombre"].values,
        }

    base = full[full["anio"] == ANIO_BASE]

    # Umbrales por categoría y modelo.
    for (categoria, modelo), g in base.groupby(["categoria", "modelo"]):
        if len(g) > 0:
            p33, p66 = np.percentile(g["mu"].values.astype(float), [33, 66])
            umbrales_riesgo[(categoria, modelo)] = {
                "p33": float(p33),
                "p66": float(p66),
            }

    # Respaldo por categoría.
    for categoria, g in base.groupby("categoria"):
        if len(g) > 0:
            p33, p66 = np.percentile(g["mu"].values.astype(float), [33, 66])
            umbrales_riesgo[categoria] = {
                "p33": float(p33),
                "p66": float(p66),
            }

    print(f"[OK] Fallback cargado: {len(indices_fallback)} índices.")
    print(f"[OK] Umbrales cargados: {len(umbrales_riesgo)} entradas.")

def _cargar_umbrales_desde_stats() -> None:
    """
    Carga umbrales de riesgo por categoría usando los nuevos CSVs:
      <categoria>_stats_2025.csv

    El riesgo bajo/medio/alto se calcula con percentiles de neighbor_mu.
    Esto hace que el nivel de riesgo sea relativo a cada categoría POI.
    """

    global umbrales_riesgo

    cargados = 0

    for categoria in CATEGORIAS:
        path = f"{categoria}_stats_{ANIO_BASE}.csv"

        if not os.path.exists(path):
            print(f"[WARN] No existe {path}. No se cargan umbrales para {categoria}.")
            continue

        try:
            df = pd.read_csv(path)

            if "neighbor_mu" not in df.columns:
                print(f"[WARN] {path} no tiene columna neighbor_mu.")
                continue

            mu = pd.to_numeric(df["neighbor_mu"], errors="coerce")
            mu = mu.replace([np.inf, -np.inf], np.nan).dropna()
            mu = mu[mu >= 0]

            if len(mu) == 0:
                print(f"[WARN] {path} no tiene valores válidos de neighbor_mu.")
                continue

            p33, p66 = np.percentile(mu.values.astype(float), [33, 66])

            umbrales_riesgo[categoria] = {
                "p33": float(p33),
                "p66": float(p66),
            }

            # También guardamos umbral por modelo para que todos usen
            # la misma escala de riesgo dentro de la categoría.
            for modelo in MODELOS_DISPONIBLES:
                umbrales_riesgo[(categoria, modelo)] = {
                    "p33": float(p33),
                    "p66": float(p66),
                }

            print(
                f"[OK] Umbrales {categoria}: "
                f"p33={p33:.2f}, p66={p66:.2f}"
            )

            cargados += 1

        except Exception as e:
            print(f"[WARN] No se pudo cargar umbrales desde {path}: {e}")

    print(f"[OK] Umbrales desde stats cargados para {cargados} categorías.")

def _cargar_umbrales_globales_desde_stats():
    """
    Calcula umbrales globales de μ usando todas las categorías.
    Sirve para que los colores del mapa sean comparables entre:
      - vista histórica
      - simulador
      - diferentes tipos de POI
    """

    global umbrales_riesgo_global

    valores = []

    for categoria in ["bares", "salud", "educacion", "policia"]:
        path = f"{categoria}_stats_2025.csv"

        if not os.path.exists(path):
            print(f"[WARN] No existe {path} para umbrales globales.")
            continue

        try:
            df = pd.read_csv(path)

            if "neighbor_mu" not in df.columns:
                print(f"[WARN] {path} no tiene columna neighbor_mu.")
                continue

            mu = pd.to_numeric(df["neighbor_mu"], errors="coerce")
            mu = mu.replace([np.inf, -np.inf], np.nan).dropna()
            mu = mu[mu >= 0]

            valores.extend(mu.tolist())

        except Exception as e:
            print(f"[WARN] Error leyendo {path}: {e}")

    if not valores:
        umbrales_riesgo_global = UMBRALES_GLOBALES_FALLBACK.copy()
        print("[WARN] Usando umbrales globales fallback.")
        return

    p33, p66 = np.percentile(valores, [33, 66])

    umbrales_riesgo_global = {
        "p33": float(p33),
        "p66": float(p66),
    }

    print(
        f"[OK] Umbrales globales: "
        f"p33={umbrales_riesgo_global['p33']:.2f}, "
        f"p66={umbrales_riesgo_global['p66']:.2f}"
    )
def _cargar_historial_campanas() -> None:
    """
    Carga el histórico de campanas gaussianas desde:
      gaussian_history_all.csv

    Este archivo permite visualizar la evolución histórica de los campos
    gaussianos sin recalcular crímenes en el backend.
    """

    global gaussian_history_cache, gaussian_history_scales

    gaussian_history_cache = {}
    gaussian_history_scales = {}

    if not os.path.exists(HISTORICAL_GAUSSIAN_CSV):
        print(f"[WARN] No existe {HISTORICAL_GAUSSIAN_CSV}. No se cargará historial.")
        return

    try:
        df = pd.read_csv(HISTORICAL_GAUSSIAN_CSV)

        required = ["categoria", "year", "lat", "lon", "mu", "sigma"]

        missing = [c for c in required if c not in df.columns]

        if missing:
            print(f"[WARN] {HISTORICAL_GAUSSIAN_CSV} no tiene columnas: {missing}")
            return

        df["categoria"] = df["categoria"].astype(str).str.lower().str.strip()
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
        df["mu"] = pd.to_numeric(df["mu"], errors="coerce").fillna(0.0)
        df["sigma"] = pd.to_numeric(df["sigma"], errors="coerce").fillna(0.0)

        if "sigma_visual" not in df.columns:
            df["sigma_visual"] = np.maximum(df["sigma"].astype(float), 20.0)

        if "radio_visual" not in df.columns:
            df["radio_visual"] = df["sigma_visual"] * 3.0

        if "name" not in df.columns:
            df["name"] = df["categoria"].str.capitalize()

        if "poi_id" not in df.columns:
            df["poi_id"] = np.arange(len(df))

        if "crimes_within_radius" not in df.columns:
            df["crimes_within_radius"] = 0

        df = df.dropna(subset=["categoria", "year", "lat", "lon"])

        df = df[df["categoria"].isin(CATEGORIAS)]

        # Escalas por categoría para mantener visualización consistente
        # entre años.
        for categoria, g in df.groupby("categoria"):
            mu = g["mu"].values.astype(float)
            sg = g["sigma"].values.astype(float)

            mu_pos = mu[mu > 0]
            sg_pos = sg[sg > 0]

            if len(mu_pos) > 0:
                mu_lo, mu_hi = np.percentile(mu_pos, [10, 90])
            else:
                mu_lo, mu_hi = 0.0, 1.0

            if len(sg_pos) > 0:
                sg_lo, sg_hi = np.percentile(sg_pos, [25, 75])
            else:
                sg_lo, sg_hi = 0.0, 1.0

            gaussian_history_scales[categoria] = {
                "mu_lo": float(mu_lo),
                "mu_hi": float(mu_hi),
                "sigma_lo": float(sg_lo),
                "sigma_hi": float(sg_hi),
            }

        # Cache por categoría y año
        for (categoria, year), g in df.groupby(["categoria", "year"]):
            records = []

            for _, row in g.iterrows():
                records.append({
                    "poi_id": int(row["poi_id"]),
                    "name": str(row["name"]),
                    "categoria": categoria,
                    "year": int(year),
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "mu": round(float(row["mu"]), 4),
                    "sigma": round(float(row["sigma"]), 4),
                    "sigma_visual": round(float(row["sigma_visual"]), 4),
                    "radio_visual": round(float(row["radio_visual"]), 4),
                    "crimes_within_radius": int(row["crimes_within_radius"]),
                })

            gaussian_history_cache[(categoria, int(year))] = records

        print(
            f"[OK] Historial de campanas cargado: "
            f"{len(gaussian_history_cache)} categoría-año."
        )

    except Exception as e:
        print(f"[WARN] Error cargando historial de campanas: {e}")
# ============================================================
# UMBRALES Y COLOR
# ============================================================

# ============================================================
# UMBRALES, PERCENTILES Y COLOR CONTINUO
# ============================================================

def _percentiles_robustos(mu_categoria, mu_global, min_n=30):
    """
    Calcula p33/p66 en escala log1p.
    Si la categoría tiene poca muestra o poca dispersión, aplica shrinkage
    hacia la distribución global.
    """

    mu_categoria = np.asarray(mu_categoria, dtype=float)
    mu_global = np.asarray(mu_global, dtype=float)

    mu_categoria = mu_categoria[np.isfinite(mu_categoria)]
    mu_global = mu_global[np.isfinite(mu_global)]

    mu_categoria = mu_categoria[mu_categoria >= 0]
    mu_global = mu_global[mu_global >= 0]

    if len(mu_global) == 0:
        mu_global = np.array([0.0, 25.0, 75.0], dtype=float)

    log_cat = np.log1p(mu_categoria)
    log_glob = np.log1p(mu_global)

    p33_g, p66_g = np.percentile(log_glob, [33, 66])

    if len(log_cat) == 0:
        return float(p33_g), float(p66_g)

    p33_c, p66_c = np.percentile(log_cat, [33, 66])

    n = len(log_cat)
    dispersion_relativa = (p66_c - p33_c) / max(p66_g - p33_g, 1e-6)

    w = min(1.0, n / min_n) * min(1.0, dispersion_relativa)

    p33 = w * p33_c + (1.0 - w) * p33_g
    p66 = w * p66_c + (1.0 - w) * p66_g

    return float(p33), float(p66)


def _percentil_continuo(mu, p33, p66):
    """
    Convierte una intensidad μ en percentil visual 0-100 usando escala log1p.
    Evita saltos bruscos entre verde, naranja y rojo.
    """

    log_mu = np.log1p(max(float(mu), 0.0))

    if log_mu <= 0:
        return 0.0

    if log_mu <= p33:
        return 33.0 * (log_mu / max(p33, 1e-6))

    if log_mu <= p66:
        return 33.0 + 33.0 * ((log_mu - p33) / max(p66 - p33, 1e-6))

    exceso = (log_mu - p66) / max(p66 - p33, 1e-6)

    return min(100.0, 66.0 + 34.0 * (1.0 - np.exp(-exceso)))


def _color_desde_percentil(pct):
    """
    Gradiente continuo:
      0   = verde
      50  = naranja
      100 = rojo
    """

    stops = [
        (0.0, (34, 197, 94)),
        (50.0, (245, 158, 11)),
        (100.0, (239, 68, 68)),
    ]

    pct = max(0.0, min(100.0, float(pct)))

    for (x0, c0), (x1, c1) in zip(stops, stops[1:]):
        if x0 <= pct <= x1:
            t = (pct - x0) / max(x1 - x0, 1e-6)

            r, g, b = [
                round(c0[i] + t * (c1[i] - c0[i]))
                for i in range(3)
            ]

            return f"#{r:02x}{g:02x}{b:02x}"

    return COLOR_VERDE


def _nivel_desde_percentil(pct):
    pct = float(pct)

    if pct >= 66.0:
        return "alto"

    if pct >= 33.0:
        return "medio"

    return "bajo"


def _clasificacion_categoria(mu: float, categoria: str) -> Dict[str, Any]:
    u = (
        umbrales_log.get(categoria)
        or umbrales_log.get("__global__")
        or {
            "p33": np.log1p(UMBRALES_FALLBACK["p33"]),
            "p66": np.log1p(UMBRALES_FALLBACK["p66"]),
        }
    )

    p33 = float(u["p33"])
    p66 = float(u["p66"])

    pct = _percentil_continuo(mu, p33, p66)

    return {
        "percentil": round(float(pct), 1),
        "color": _color_desde_percentil(pct),
        "nivel": _nivel_desde_percentil(pct),
        "p33_log": p33,
        "p66_log": p66,
    }


def _clasificacion_global(mu: float) -> Dict[str, Any]:
    u = (
        umbrales_log.get("__global__")
        or {
            "p33": np.log1p(UMBRALES_GLOBALES_FALLBACK["p33"]),
            "p66": np.log1p(UMBRALES_GLOBALES_FALLBACK["p66"]),
        }
    )

    p33 = float(u["p33"])
    p66 = float(u["p66"])

    pct = _percentil_continuo(mu, p33, p66)

    return {
        "percentil": round(float(pct), 1),
        "color": _color_desde_percentil(pct),
        "nivel": _nivel_desde_percentil(pct),
        "p33_log": p33,
        "p66_log": p66,
    }


def clasificar_color(mu: float, categoria: str, modelo: str = None):
    """
    Compatibilidad con el frontend actual.
    Internamente ya usa percentil continuo.
    """

    info = _clasificacion_categoria(
        mu=mu,
        categoria=categoria,
    )

    return info["color"], info["nivel"]


def clasificar_color_global(mu: float):
    """
    Compatibilidad con el frontend actual.
    Internamente ya usa percentil continuo global.
    """

    info = _clasificacion_global(mu)

    return info["color"], info["nivel"]


def _cargar_umbrales_log_desde_stats() -> None:
    """
    Carga umbrales robustos en escala log1p desde:
      bares_stats_2025.csv
      salud_stats_2025.csv
      educacion_stats_2025.csv
      policia_stats_2025.csv

    Usa shrinkage hacia la distribución global para categorías con poca
    muestra o distribución degenerada.
    """

    global umbrales_log, umbrales_riesgo, umbrales_riesgo_global

    valores_por_categoria = {}
    valores_globales = []

    for categoria in CATEGORIAS:
        path = f"{categoria}_stats_{ANIO_BASE}.csv"

        if not os.path.exists(path):
            print(f"[WARN] No existe {path}. No se cargan umbrales log para {categoria}.")
            valores_por_categoria[categoria] = np.array([], dtype=float)
            continue

        try:
            df = pd.read_csv(path)

            if "neighbor_mu" not in df.columns:
                print(f"[WARN] {path} no tiene columna neighbor_mu.")
                valores_por_categoria[categoria] = np.array([], dtype=float)
                continue

            mu = pd.to_numeric(df["neighbor_mu"], errors="coerce")
            mu = mu.replace([np.inf, -np.inf], np.nan).dropna()
            mu = mu[mu >= 0].values.astype(float)

            valores_por_categoria[categoria] = mu
            valores_globales.extend(mu.tolist())

        except Exception as e:
            print(f"[WARN] Error leyendo {path}: {e}")
            valores_por_categoria[categoria] = np.array([], dtype=float)

    valores_globales = np.asarray(valores_globales, dtype=float)

    if len(valores_globales) == 0:
        valores_globales = np.array(
            [
                UMBRALES_GLOBALES_FALLBACK["p33"],
                UMBRALES_GLOBALES_FALLBACK["p66"],
            ],
            dtype=float,
        )

    p33_g, p66_g = np.percentile(np.log1p(valores_globales), [33, 66])

    umbrales_log["__global__"] = {
        "p33": float(p33_g),
        "p66": float(p66_g),
    }

    umbrales_riesgo_global = {
        "p33": float(np.expm1(p33_g)),
        "p66": float(np.expm1(p66_g)),
        "p33_log": float(p33_g),
        "p66_log": float(p66_g),
    }

    for categoria in CATEGORIAS:
        p33, p66 = _percentiles_robustos(
            mu_categoria=valores_por_categoria.get(categoria, []),
            mu_global=valores_globales,
            min_n=30,
        )

        umbrales_log[categoria] = {
            "p33": float(p33),
            "p66": float(p66),
        }

        # Mantener compatibilidad con código viejo que espera p33/p66 en escala real.
        umbrales_riesgo[categoria] = {
            "p33": float(np.expm1(p33)),
            "p66": float(np.expm1(p66)),
            "p33_log": float(p33),
            "p66_log": float(p66),
        }

        for modelo in MODELOS_DISPONIBLES:
            umbrales_riesgo[(categoria, modelo)] = umbrales_riesgo[categoria]

        print(
            f"[OK] Umbrales robustos {categoria}: "
            f"p33_log={p33:.4f}, p66_log={p66:.4f}, "
            f"p33={np.expm1(p33):.2f}, p66={np.expm1(p66):.2f}"
        )

def _fallback_nn(
    lat: float,
    lon: float,
    categoria: str,
    modelo: str,
    anio: int
) -> Optional[Tuple[float, float, float, str, int]]:
    """
    Busca la predicción precalculada más cercana.
    """

    key = (categoria, modelo, anio)

    if key not in indices_fallback:
        candidatos = (
            [k for k in indices_fallback if k[0] == categoria and k[1] == modelo]
            or [k for k in indices_fallback if k[0] == categoria]
        )

        if not candidatos:
            return None

        key = min(candidatos, key=lambda k: abs(k[2] - anio))

    idx = indices_fallback[key]

    d, p = idx["tree"].query(
        np.radians([[lat, lon]]),
        k=1,
    )

    i = int(p[0][0])

    distancia_m = float(d[0][0]) * 6_371_000

    return (
        float(idx["mu"][i]),
        float(idx["sigma"][i]),
        distancia_m,
        str(idx["nombre"][i]),
        int(key[2]),
    )


# ============================================================
# POIS CERCANOS PARA FALLBACK
# ============================================================

def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Distancia haversine en metros.
    """

    from math import radians, sin, cos, asin, sqrt

    r = 6_371_000

    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)

    a = (
        sin(dlat / 2) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    )

    return 2 * r * asin(sqrt(a))


def _pois_cercanos_cache(
    lat: float,
    lon: float,
    radio_m: float = 450,
    max_total: int = 10
) -> List[Dict[str, Any]]:
    """
    Busca POIs cercanos usando la lista ya cargada para el frontend.
    Sirve como respaldo si el simulador real no está activo.
    """

    resultados = []

    for poi in pois_referencia_cache:
        d = _haversine_m(
            lat,
            lon,
            float(poi["lat"]),
            float(poi["lon"]),
        )

        if d <= radio_m:
            resultados.append({
                "categoria": poi["categoria"],
                "nombre": poi["nombre"],
                "dist_m": round(float(d), 1),
            })

    resultados.sort(key=lambda x: x["dist_m"])

    return resultados[:max_total]


def obtener_pois_cercanos(lat: float, lon: float) -> List[Dict[str, Any]]:
    """
    Devuelve POIs reales cercanos desde el simulador real si existe.
    Si no, usa la cache cargada desde GeoJSON.

    El radio de 450 m se usa solo como contexto urbano para la interfaz.
    No participa en la formación de los parámetros gaussianos μ y σ.
    """

    if modo_real and simulador is not None:
        try:
            return simulador.pois_cercanos(
                lat=lat,
                lon=lon,
                radio_m=450,
                max_por_cat=4,
            )
        except Exception as e:
            print(f"[WARN] simulador.pois_cercanos falló: {e}")

    return _pois_cercanos_cache(
        lat=lat,
        lon=lon,
        radio_m=450,
        max_total=12,
    )

def _distancia_m_aprox(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat_mean = np.radians((lat1 + lat2) / 2.0)

    dx = (lon2 - lon1) * 111_320.0 * np.cos(lat_mean)
    dy = (lat2 - lat1) * 110_540.0

    return float(np.sqrt(dx * dx + dy * dy))


def _blend_logspace(a: float, b: float, weight_a: float) -> float:
    a = max(float(a), 0.0)
    b = max(float(b), 0.0)

    value = np.expm1(
        weight_a * np.log1p(a)
        + (1.0 - weight_a) * np.log1p(b)
    )

    return float(max(value, 0.0))


def _contexto_historico_categoria(
    lat: float,
    lon: float,
    categoria: str,
    anio: int = CATEGORY_CONTEXT_YEAR,
) -> Dict[str, Any]:
    key = (categoria, int(anio))
    items = gaussian_history_cache.get(key, [])

    if not items:
        return {
            "available": False,
            "year": int(anio),
            "context_mu": None,
            "context_sigma": None,
            "n_context": 0,
            "min_dist_m": None,
        }

    rows = []

    for item in items:
        try:
            item_lat = float(item["lat"])
            item_lon = float(item["lon"])
            item_mu = float(item.get("mu", 0.0))
            item_sigma = float(item.get("sigma", 0.0))

            dist_m = _distancia_m_aprox(
                lat1=lat,
                lon1=lon,
                lat2=item_lat,
                lon2=item_lon,
            )

            if dist_m <= CATEGORY_CONTEXT_RADIUS_M:
                rows.append({
                    "dist_m": dist_m,
                    "mu": max(item_mu, 0.0),
                    "sigma": max(item_sigma, 0.0),
                })

        except Exception:
            continue

    # Si no hay POIs dentro del radio, usar los 8 más cercanos.
    if not rows:
        nearest = []

        for item in items:
            try:
                item_lat = float(item["lat"])
                item_lon = float(item["lon"])
                item_mu = float(item.get("mu", 0.0))
                item_sigma = float(item.get("sigma", 0.0))

                dist_m = _distancia_m_aprox(
                    lat1=lat,
                    lon1=lon,
                    lat2=item_lat,
                    lon2=item_lon,
                )

                nearest.append({
                    "dist_m": dist_m,
                    "mu": max(item_mu, 0.0),
                    "sigma": max(item_sigma, 0.0),
                })

            except Exception:
                continue

        nearest = sorted(nearest, key=lambda x: x["dist_m"])
        rows = nearest[:8]

    if not rows:
        return {
            "available": False,
            "year": int(anio),
            "context_mu": None,
            "context_sigma": None,
            "n_context": 0,
            "min_dist_m": None,
        }

    d = np.array([r["dist_m"] for r in rows], dtype=float)
    mu = np.array([r["mu"] for r in rows], dtype=float)
    sigma = np.array([r["sigma"] for r in rows], dtype=float)

    weights = np.exp(
        -0.5 * (d / CATEGORY_CONTEXT_BANDWIDTH_M) ** 2
    )

    weight_sum = float(weights.sum())

    if weight_sum <= 1e-12:
        context_mu = float(np.mean(mu))
        context_sigma = float(np.mean(sigma))
    else:
        context_mu = float(np.sum(weights * mu) / weight_sum)
        context_sigma = float(np.sum(weights * sigma) / weight_sum)

    return {
        "available": True,
        "year": int(anio),
        "context_mu": round(context_mu, 4),
        "context_sigma": round(context_sigma, 4),
        "n_context": int(len(rows)),
        "min_dist_m": round(float(np.min(d)), 1),
        "radius_m": float(CATEGORY_CONTEXT_RADIUS_M),
        "bandwidth_m": float(CATEGORY_CONTEXT_BANDWIDTH_M),
    }

def _contexto_ambiental_compartido(
    lat: float,
    lon: float,
    anio: int,
) -> Dict[str, Any]:
    """
    Contexto ambiental común para todas las categorías.
    No depende de bares/salud/educación/policía.
    Sirve para explicar que el punto tiene una intensidad histórica común,
    y cada modelo/categoría la reinterpreta de forma distinta.
    """

    anio_contexto = int(max(2018, min(anio, 2025)))

    # Mejor caso: usar el simulador real, porque calcula la intensidad
    # directamente desde crímenes históricos.
    if modo_real and simulador is not None:
        try:
            contexto = simulador.intensidad_ambiental_punto(
                lat=lat,
                lon=lon,
                anio=anio_contexto,
            )

            mu_amb = float(contexto.get("mu", 0.0))
            sigma_amb = float(contexto.get("sigma", 0.0))

            info = _clasificacion_global(mu_amb)

            return {
                "available": True,
                "source": "crime_history_point",
                "year": anio_contexto,
                "mu": round(mu_amb, 2),
                "sigma": round(sigma_amb, 2),
                "percentil": info["percentil"],
                "color": info["color"],
                "nivel": info["nivel"],
            }

        except Exception as e:
            print(f"[WARN] No se pudo calcular contexto ambiental real: {e}")

    # Fallback: usar gaussian_history_cache poolando las 4 categorías.
    rows = []

    for categoria in CATEGORIAS:
        items = gaussian_history_cache.get((categoria, anio_contexto), [])

        for item in items:
            try:
                item_lat = float(item["lat"])
                item_lon = float(item["lon"])
                item_mu = max(float(item.get("mu", 0.0)), 0.0)
                item_sigma = max(float(item.get("sigma", 0.0)), 0.0)

                dist_m = _distancia_m_aprox(
                    lat1=lat,
                    lon1=lon,
                    lat2=item_lat,
                    lon2=item_lon,
                )

                if dist_m <= CATEGORY_CONTEXT_RADIUS_M:
                    rows.append({
                        "dist_m": dist_m,
                        "mu": item_mu,
                        "sigma": item_sigma,
                    })

            except Exception:
                continue

    if not rows:
        return {
            "available": False,
            "source": "none",
            "year": anio_contexto,
            "mu": 0.0,
            "sigma": 0.0,
            "percentil": 0.0,
            "color": COLOR_VERDE,
            "nivel": "bajo",
        }

    d = np.array([r["dist_m"] for r in rows], dtype=float)
    mu = np.array([r["mu"] for r in rows], dtype=float)
    sigma = np.array([r["sigma"] for r in rows], dtype=float)

    weights = np.exp(
        -0.5 * (d / CATEGORY_CONTEXT_BANDWIDTH_M) ** 2
    )

    weight_sum = float(weights.sum())

    if weight_sum <= 1e-12:
        mu_amb = float(np.mean(mu))
        sigma_amb = float(np.mean(sigma))
    else:
        mu_amb = float(np.sum(weights * mu) / weight_sum)
        sigma_amb = float(np.sum(weights * sigma) / weight_sum)

    info = _clasificacion_global(mu_amb)

    return {
        "available": True,
        "source": "pooled_gaussian_history",
        "year": anio_contexto,
        "mu": round(mu_amb, 2),
        "sigma": round(sigma_amb, 2),
        "percentil": info["percentil"],
        "color": info["color"],
        "nivel": info["nivel"],
        "n_context": int(len(rows)),
        "min_dist_m": round(float(np.min(d)), 1),
    }

def _calibrar_con_contexto_historico_categoria(
    mu_modelo: float,
    sigma_modelo: float,
    lat: float,
    lon: float,
    categoria: str,
) -> Dict[str, Any]:
    contexto = _contexto_historico_categoria(
        lat=lat,
        lon=lon,
        categoria=categoria,
        anio=CATEGORY_CONTEXT_YEAR,
    )

    if not USE_CATEGORY_HISTORICAL_CONTEXT or not contexto.get("available"):
        return {
            "mu_final": float(max(mu_modelo, 0.0)),
            "sigma_final": float(max(sigma_modelo, 0.0)),
            "contexto_categoria": contexto,
            "applied": False,
        }

    context_mu = float(contexto["context_mu"])
    context_sigma = float(contexto["context_sigma"])

    mu_final = _blend_logspace(
        a=mu_modelo,
        b=context_mu,
        weight_a=CATEGORY_MODEL_WEIGHT,
    )

    sigma_final = _blend_logspace(
        a=sigma_modelo,
        b=context_sigma,
        weight_a=CATEGORY_MODEL_WEIGHT,
    )

    return {
        "mu_final": float(max(mu_final, 0.0)),
        "sigma_final": float(max(sigma_final, 0.0)),
        "contexto_categoria": contexto,
        "applied": True,
        "model_weight": float(CATEGORY_MODEL_WEIGHT),
        "context_weight": float(CATEGORY_CONTEXT_WEIGHT),
        "raw_model_mu": round(float(mu_modelo), 4),
        "raw_model_sigma": round(float(sigma_modelo), 4),
    }

def predecir_interno(
    lat: float,
    lon: float,
    categoria: str,
    modelo: str,
    anio: int
) -> Dict[str, Any]:
    """
    Predice μ y σ para un punto.

    En modo real:
      - GNN usa simulador.predecir()
      - XGBoost/SVR usan simulador.predecir_tabular()

    En fallback:
      - usa nearest neighbor de predicciones precalculadas.
    """

    categoria = validar_categoria(categoria)
    modelo = validar_modelo(modelo)

    print(
    f"[REQUEST PREDICCION] categoria={categoria} "
    f"modelo={modelo} anio={anio} "
    f"lat={lat:.6f} lon={lon:.6f}",
    flush=True,
    )

    # ------------------------------------------------------------
    # MODO REAL
    # ------------------------------------------------------------
    if modo_real and simulador is not None:
        try:
            if modelo in ("xgboost", "svr"):
                mu, sigma = simulador.predecir_tabular(
                    lat=lat,
                    lon=lon,
                    categoria=categoria,
                    modelo=modelo,
                    anio_objetivo=anio,
                )
            else:
                mu, sigma = simulador.predecir(
                    lat=lat,
                    lon=lon,
                    categoria=categoria,
                    anio_objetivo=anio,
                )

            mu = max(float(mu), 0.0)

            mu_modelo_original = max(float(mu), 0.0)
            sigma_modelo_original = max(float(sigma), 0.0)

            calib_categoria = _calibrar_con_contexto_historico_categoria(
                mu_modelo=mu_modelo_original,
                sigma_modelo=sigma_modelo_original,
                lat=lat,
                lon=lon,
                categoria=categoria,
            )

            mu = max(float(calib_categoria["mu_final"]), 0.0)
            sigma_modelo = max(float(calib_categoria["sigma_final"]), 0.0)
            sigma_visual = max(sigma_modelo, 20.0)

            print(
                f"[DEBUG CATEGORY CONTEXT] categoria={categoria} "
                f"mu_modelo={mu_modelo_original:.2f} "
                f"context_mu={calib_categoria.get('contexto_categoria', {}).get('context_mu')} "
                f"mu_final={mu:.2f}",
                flush=True,
                )

            color_categoria, nivel_categoria = clasificar_color(
                mu=mu,
                categoria=categoria,
                modelo=modelo,
            )

            color_global, nivel_global = clasificar_color_global(mu)
            info_categoria = _clasificacion_categoria(
                mu=mu,
                categoria=categoria,
            )

            info_global_pred = _clasificacion_global(mu)

            anio_ambiental = min(max(anio - 1, 2018), 2025)

            contexto_ambiental = _contexto_ambiental_compartido(
                lat=lat,
                lon=lon,
                anio=anio_ambiental,
            )

            return {
                "modelo": modelo,
                "categoria": categoria,
                "modo": "simulacion_poi_nuevo",

                "mu": round(mu, 2),
                "sigma": round(sigma_modelo, 2),
                "sigma_visual": round(sigma_visual, 2),
                "radio_visual": round(sigma_visual * 3, 2),

                "mu_modelo_original": round(mu_modelo_original, 2),
                "sigma_modelo_original": round(sigma_modelo_original, 2),

                "color": info_categoria["color"],
                "nivel_riesgo": info_categoria["nivel"],
                "percentil_categoria": info_categoria["percentil"],
                "color_gradiente": info_categoria["color"],

                "color_global": info_global_pred["color"],
                "nivel_riesgo_global": info_global_pred["nivel"],
                "percentil_global": info_global_pred["percentil"],

                "contexto_ambiental": contexto_ambiental,

                "color_categoria": color_categoria,
                "nivel_riesgo_categoria": nivel_categoria,
                "risk_scope_categoria": "relative_to_selected_poi_category",

                "contexto_categoria": calib_categoria,

                "contexto_gnn": (
                    getattr(simulador, "_last_gnn_context", {})
                    if modelo == "gnn"
                    else {}
                ),

                "metricas": METRICAS_MODELOS.get(categoria, {}).get(modelo, {}),
                
            }

        except Exception as e:
            print(f"[WARN] Falló predicción real {categoria}/{modelo}: {e}")
            print("[INFO] Intentando fallback nearest-neighbor.")

    # ------------------------------------------------------------
    # FALLBACK
    # ------------------------------------------------------------
    res = _fallback_nn(
        lat=lat,
        lon=lon,
        categoria=categoria,
        modelo=modelo,
        anio=anio,
    )

    if res is None:
        color, nivel = clasificar_color(
            mu=0.0,
            categoria=categoria,
            modelo=modelo,
        )

        return {
            "modelo": modelo,
            "categoria": categoria,
            "modo": "sin_datos",

            "mu": 0.0,
            "sigma": 0.0,
            "sigma_visual": 20.0,
            "radio_visual": 60.0,

            "color": color,
            "nivel_riesgo": nivel,
            "risk_scope": "relative_to_selected_poi_category",

            "contexto_gnn": {},

            "metricas": METRICAS_MODELOS.get(categoria, {}).get(modelo, {}),
            "aviso": f"Sin datos para {categoria}/{modelo}.",
        }

    mu, sigma, dist_m, nombre, anio_real = res

    mu = max(float(mu), 0.0)
    sigma_modelo = max(float(sigma), 0.0)
    sigma_visual = max(sigma_modelo, 20.0)

    color, nivel = clasificar_color(
        mu=mu,
        categoria=categoria,
        modelo=modelo,
    )

    return {
        "modelo": modelo,
        "categoria": categoria,
        "modo": "poi_cercano_precalculado",

        "mu": round(mu, 2),
        "sigma": round(sigma_modelo, 2),
        "sigma_visual": round(sigma_visual, 2),
        "radio_visual": round(sigma_visual * 3, 2),

        "color": color,
        "nivel_riesgo": nivel,
        "risk_scope": "relative_to_selected_poi_category",

        "contexto_gnn": {},

        "poi_cercano": nombre,
        "dist_poi_m": round(float(dist_m), 1),
        "anio_servido": int(anio_real),

        "metricas": METRICAS_MODELOS.get(categoria, {}).get(modelo, {}),
    }


# ============================================================
# ENDPOINTS USADOS POR EL FRONTEND
# ============================================================

@app.get("/estado")
def estado() -> Dict[str, Any]:
    """
    Endpoint de diagnóstico.
    """

    umbrales_json = {
        f"{k[0]}/{k[1]}" if isinstance(k, tuple) else str(k): v
        for k, v in umbrales_riesgo.items()
    }

    return {
        "modo_real": modo_real,
        "model_dir": MODEL_DIR,
        "crimes_path": CRIMES_PATH,
        "categorias": CATEGORIAS,
        "modelos": MODELOS_DISPONIBLES,
        "total_pois_referencia": len(pois_referencia_cache),
        "total_indices_fallback": len(indices_fallback),
        "umbrales": umbrales_json,
        "historical_gaussian_csv": HISTORICAL_GAUSSIAN_CSV,
        "total_historial_campanas": len(gaussian_history_cache),
    }


@app.get("/pois_referencia")
def pois_referencia() -> Dict[str, Any]:
    """
    Devuelve POIs reales para pintarlos en el mapa.
    """

    return {
        "pois": pois_referencia_cache,
        "total": len(pois_referencia_cache),
    }


@app.post("/comparar_punto")
def comparar_punto(c: ConsultaMapa) -> Dict[str, Any]:
    """
    Endpoint principal usado por el frontend.

    Predice solo con el modelo seleccionado por el usuario.
    También devuelve información de horizonte temporal y confianza
    para años posteriores a 2025.
    """

    categoria = validar_categoria(c.categoria)
    modelo = validar_modelo(c.modelo)

    seleccionado = predecir_interno(
        lat=c.lat,
        lon=c.lon,
        categoria=categoria,
        modelo=modelo,
        anio=c.anio,
    )

    pois_cercanos = obtener_pois_cercanos(
        lat=c.lat,
        lon=c.lon,
    )

    es_base = c.anio == ANIO_BASE
    forecast_horizon = max(0, c.anio - ANIO_BASE)

    if forecast_horizon == 0:
        confidence = "high"
    elif forecast_horizon <= 2:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "lat": c.lat,
        "lon": c.lon,
        "categoria": categoria,
        "anio": c.anio,

        "modelo_seleccionado": modelo,
        "seleccionado": seleccionado,

        # No calculamos todos los modelos aquí para evitar carga innecesaria.
        "comparacion": [],

        "pois_cercanos": pois_cercanos,

        "es_anio_base": es_base,
        "forecast_horizon": forecast_horizon,
        "confidence": confidence,
        "inferencia": "real" if es_base else "autoregressive"
    }

@app.post("/comparar_4_categorias")
def comparar_4_categorias(c: ConsultaComparativa) -> Dict[str, Any]:
    """
    Calcula las 4 categorías en el mismo punto.
    Esto permite que el frontend guarde un solo punto con 4 lecturas:
      bares, salud, educacion, policia.
    """

    modelo = validar_modelo(c.modelo)

    resultados = {}

    for categoria in CATEGORIAS:
        resultados[categoria] = predecir_interno(
            lat=c.lat,
            lon=c.lon,
            categoria=categoria,
            modelo=modelo,
            anio=c.anio,
        )

    pois_cercanos = obtener_pois_cercanos(
        lat=c.lat,
        lon=c.lon,
    )

    es_base = c.anio == ANIO_BASE
    forecast_horizon = max(0, c.anio - ANIO_BASE)

    if forecast_horizon == 0:
        confidence = "high"
    elif forecast_horizon <= 2:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "lat": c.lat,
        "lon": c.lon,
        "anio": c.anio,
        "modelo": modelo,
        "resultados": resultados,
        "pois_cercanos": pois_cercanos,
        "es_anio_base": es_base,
        "forecast_horizon": forecast_horizon,
        "confidence": confidence,
        "inferencia": "real" if es_base else "autoregressive",
    } 

@app.get("/historial_campanas")
def historial_campanas(categoria: str, anio: int) -> Dict[str, Any]:
    """
    Devuelve las campanas gaussianas históricas para una categoría y año.

    Esta vista usa gaussian_history_all.csv ya precalculado.
    Los colores deben ser comparables con el simulador usando p33/p66.
    """

    categoria = validar_categoria(categoria)

    if anio < 2018 or anio > 2025:
        return {
            "categoria": categoria,
            "anio": int(anio),
            "items": [],
            "total": 0,
            "scale": {
                "mu_lo": 0.0,
                "mu_hi": 1.0,
                "sigma_lo": 0.0,
                "sigma_hi": 1.0,
                "p33": 0.0,
                "p66": 1.0,
            },
            "aviso": "Año fuera del rango histórico disponible.",
        }

    key = (categoria, int(anio))
    items = gaussian_history_cache.get(key, [])

    # 1. Primero obtenemos la escala visual histórica.
    base_scale = gaussian_history_scales.get(
        categoria,
        {
            "mu_lo": 0.0,
            "mu_hi": 1.0,
            "sigma_lo": 0.0,
            "sigma_hi": 1.0,
        }
    )

    # 2. Luego obtenemos los umbrales de riesgo usados por el simulador.
    risk_thresholds_categoria = (
    umbrales_riesgo.get(categoria)
    or UMBRALES_FALLBACK
    )

    risk_thresholds_global = (
        umbrales_riesgo_global
        or UMBRALES_GLOBALES_FALLBACK
    )

    # 3. Finalmente unimos ambas escalas.

    scale = {
        **base_scale,

        # Umbrales principales para colorear histórico:
        # escala global comparable con el simulador
        "p33": float(risk_thresholds_global.get("p33", 0.0)),
        "p66": float(risk_thresholds_global.get("p66", 1.0)),

        # Umbrales relativos por categoría, solo para referencia
        "p33_categoria": float(risk_thresholds_categoria.get("p33", 0.0)),
        "p66_categoria": float(risk_thresholds_categoria.get("p66", 1.0)),
    }

    return {
        "categoria": categoria,
        "anio": int(anio),
        "items": items,
        "total": len(items),
        "scale": scale,
    }
# ============================================================
# INICIALIZACIÓN
# ============================================================

_intentar_cargar_simulador()
_precalentar_modelos_tabulares()
_cargar_fallback_y_umbrales()
_cargar_umbrales_desde_stats()
_cargar_umbrales_globales_desde_stats()
_cargar_umbrales_log_desde_stats()
_cargar_pois_referencia_geojson()
_cargar_historial_campanas()

print("=" * 70)
print("[INFO] Backend listo.")
print(f"[INFO] modo_real = {modo_real}")
print(f"[INFO] CRIMES_PATH = {CRIMES_PATH}")
print(f"[INFO] MODEL_DIR = {MODEL_DIR}")
print(f"[INFO] POIs referencia = {len(pois_referencia_cache)}")
print(f"[INFO] Índices fallback = {len(indices_fallback)}")
print(f"[INFO] Umbrales = {len(umbrales_riesgo)}")
print("=" * 70)