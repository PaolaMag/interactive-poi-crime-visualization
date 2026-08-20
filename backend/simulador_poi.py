"""
simulador_poi.py — Inferencia REAL de un POI NUEVO en un punto arbitrario
=========================================================================
Replica build_features() del notebook, pero para UN punto (lat, lon) nuevo
en lugar de los POIs del dataset. Responde la pregunta de la tesis:
"¿qué intensidad de crimen tendría un POI nuevo de tipo X si lo abro aquí?"

Construye las 7 features EN EL ORDEN EXACTO del entrenamiento:
  [feat_is_near_poi, feat_mu, feat_sigma, feat_crime_count,
   feat_crime_violent, feat_crime_disorder, feat_crime_drug]

y arma la ventana temporal LOOKBACK (3 años) para alimentar la GNN, que
predice el delta de (mu, sigma) en espacio log — idéntico al entrenamiento.

Este módulo carga SOLO el histórico de crímenes y los POIs en memoria
(no usa osmnx ni el grafo vial: para un punto aislado el grafo no aporta,
ya que la GNN se evalúa como nodo sin aristas). Vive dentro del backend.

NOTA METODOLÓGICA (declarar en la tesis):
  Para un POI nuevo, feat_mu/feat_sigma se calculan desde la intensidad
  gaussiana del crimen histórico REAL alrededor del punto (propiedad de la
  zona, no del POI). El modelo estima cómo evolucionaría esa intensidad.
  feat_is_near_poi se fija en 1 (estamos introduciendo el POI).
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import joblib
from sklearn.neighbors import BallTree
from shapely.geometry import Point

# torch se importa de forma diferida (lazy) dentro de los métodos de la GNN,
# para que XGBoost/SVR funcionen aunque torch/torch_geometric no estén.

# --- Constantes IDÉNTICAS al notebook ---
WGS84_CRS  = "EPSG:4326"
METRIC_CRS = "EPSG:26910"
WEB_CRS    = "EPSG:3857"
LOOKBACK   = 3
YEARS      = list(range(2018, 2026))
BANDWIDTH_M    = 60.0
CUTOFF_M       = 1200.0
RADIUS_COUNT_M = 200.0
NEIGHBOR_R_M   = 450.0

GNN_CONTEXT_K = 12
GNN_CONTEXT_RADIUS_M = 1200.0
GNN_MIN_CONTEXT_NEIGHBORS = 3
GNN_MODEL_WEIGHT = 0.65
GNN_USE_LOCAL_CALIBRATION = False

VIOLENT_SET = {"ASSAULT","ROBBERY","HOMICIDE","RAPE","SEX OFFENSE","WEAPONS CARRYING ETC","WEAPONS OFFENSE","PROSTITUTION","SUICIDE"}
DISORDER_SET = {"DISORDERLY CONDUCT","SUSPICIOUS OCC","SUSPICIOUS","LIQUOR LAWS","GAMBLING","CIVIL SIDEWALKS"}
DRUG_SET = {"DRUG OFFENSE","DRUG VIOLATION"}

FEAT_COLS = ["feat_is_near_poi","feat_mu","feat_sigma","feat_crime_count",
             "feat_crime_violent","feat_crime_disorder","feat_crime_drug"]
IDX_MU, IDX_SIGMA = 1, 2


class SimuladorPOI:
    """Mantiene en memoria el grafo, los crímenes y los POIs por categoría."""

    def __init__(self, crimes_path, pois_paths, sf_bbox=None, model_dir="modelos_v2"):
        self.model_dir = model_dir
        print("[SIM] Cargando histórico de crímenes...")
        self.crimes = self._load_crimes(crimes_path)

        # POIs por categoría
        self.pois_por_cat = {}
        self._pois_metric_por_cat = {}
        self._pois_tree_por_cat = {}

        for cat, path in pois_paths.items():
            try:
                g = gpd.read_file(path)
                g = g[g.geometry.notna()].copy()

                if g.crs is None:
                    g = g.set_crs(WGS84_CRS)
                else:
                    g = g.to_crs(WGS84_CRS)

                # Asegurar geometría puntual
                g["geometry"] = g.geometry.apply(
                    lambda geom: geom if geom.geom_type == "Point" else geom.centroid
                )

                self.pois_por_cat[cat] = g

                gm = g.to_crs(METRIC_CRS).copy()
                gm["geometry"] = gm.geometry.apply(
                    lambda geom: geom if geom.geom_type == "Point" else geom.centroid
                )

                xy = np.array(
                    [(p.x, p.y) for p in gm.geometry],
                    dtype=float
                )

                self._pois_metric_por_cat[cat] = {
                    "gdf": gm,
                    "xy": xy,
                }

                if len(xy) > 0:
                    self._pois_tree_por_cat[cat] = BallTree(
                        xy,
                        metric="euclidean"
                    )
                else:
                    self._pois_tree_por_cat[cat] = None

                print(f"[SIM] POIs contexto {cat}: {len(xy)} cargados.")

            except Exception as e:
                print(f"[SIM][WARN] POIs {cat}: {e}")

        # Precalcular crímenes por año en métrico + árboles (acelera mucho)
        self._crime_xy_por_anio = {}
        self._crime_flags_por_anio = {}
        for y in YEARS:
            cr_y = self.crimes[self.crimes["year"] == y].to_crs(METRIC_CRS)
            if len(cr_y) == 0:
                self._crime_xy_por_anio[y] = np.empty((0, 2))
                self._crime_flags_por_anio[y] = {}
                continue
            xy = np.array([(p.x, p.y) for p in cr_y.geometry], dtype=float)
            cat_up = cr_y["incident_category"].fillna("").str.upper()
            self._crime_xy_por_anio[y] = xy
            self._crime_flags_por_anio[y] = {
                "violent": cat_up.isin(VIOLENT_SET).values,
                "disorder": cat_up.isin(DISORDER_SET).values,
                "drug": cat_up.isin(DRUG_SET).values,
            }

        # Cache de modelos GNN + metadatos
        self._gnn_cache = {}
        self._tabular_cache = {}
        print("[SIM] Simulador listo.")

    def _load_crimes(self, path):
        cr = gpd.read_file(path)
        if cr.crs is None:
            cr = cr.set_crs(WGS84_CRS)
        elif cr.crs.to_epsg() != 4326:
            cr = cr.to_crs(WGS84_CRS)
        if "incident_date" in cr.columns:
            cr["year"] = pd.to_datetime(cr["incident_date"], errors="coerce").dt.year
        elif "incident_year" in cr.columns:
            cr["year"] = pd.to_numeric(cr["incident_year"], errors="coerce")
        cr = cr[cr.geometry.notna()]
        return cr[(cr["year"] >= 2018) & (cr["year"] <= 2025)]

    def _cargar_gnn(self, categoria):
        if categoria in self._gnn_cache:
            return self._gnn_cache[categoria]
        import torch  # lazy: solo si se usa la GNN
        from main_model import GatedSTGNN  # arquitectura compartida
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        meta = joblib.load(f"{self.model_dir}/stgnn_normalization_metadata_{categoria}.joblib")
        model = GatedSTGNN(in_ch=7, hidden=64, dropout=0.15).to(device)
        model.load_state_dict(torch.load(
            f"{self.model_dir}/best_model_gnn_{categoria}.pt", map_location=device))
        model.eval()
        self._gnn_cache[categoria] = (model, meta, device)
        return self._gnn_cache[categoria]
    
    def _gaussian_mu_sigma_punto(self, px, py, crime_xy):
        """
        Calcula la representación gaussiana corregida para un punto.

        mu:
            suma de pesos gaussianos de crímenes alrededor del punto.

        sigma:
            dispersión espacial ponderada de los crímenes alrededor del punto.

        Esta función debe coincidir con la definición usada para generar
        los nuevos CSVs y entrenar los modelos actualizados.
        """

        if crime_xy.shape[0] == 0:
            return 0.0, 0.0

        point_xy = np.array([px, py], dtype=float)

        d2 = np.sum((crime_xy - point_xy) ** 2, axis=1)
        dentro = d2 <= CUTOFF_M ** 2

        if not dentro.any():
            return 0.0, 0.0

        d2_local = d2[dentro]

        weights = np.exp(
            -0.5 * d2_local / (BANDWIDTH_M ** 2)
        )

        weight_sum = weights.sum()

        if weight_sum <= 1e-12:
            return 0.0, 0.0

        mu = float(weight_sum)

        sigma = float(
            np.sqrt(np.sum(weights * d2_local) / weight_sum)
        )

        return mu, sigma
    
    def _lonlat_to_metric_xy(self, lat, lon):
        """
        Convierte lat/lon WGS84 a coordenadas métricas EPSG:26910.
        """

        p_metric = (
            gpd.GeoSeries([Point(lon, lat)], crs=WGS84_CRS)
            .to_crs(METRIC_CRS)
            .iloc[0]
        )

        return float(p_metric.x), float(p_metric.y)


    def _features_xy_anio(self, px, py, anio):
        """
        Construye las 7 features para una coordenada métrica ya calculada.

        Orden:
        [feat_is_near_poi, feat_mu, feat_sigma, feat_crime_count,
        feat_crime_violent, feat_crime_disorder, feat_crime_drug]
        """

        crime_xy = self._crime_xy_por_anio.get(
            anio,
            np.empty((0, 2))
        )

        flags = self._crime_flags_por_anio.get(anio, {})

        feat_mu, feat_sigma = self._gaussian_mu_sigma_punto(
            px=px,
            py=py,
            crime_xy=crime_xy,
        )

        feat_count = feat_v = feat_d = feat_dr = 0.0

        if crime_xy.shape[0] > 0:
            point_xy = np.array([px, py], dtype=float)

            d2 = np.sum((crime_xy - point_xy) ** 2, axis=1)
            cerca = d2 <= RADIUS_COUNT_M ** 2

            feat_count = float(cerca.sum())

            if flags:
                feat_v = float(flags["violent"][cerca].sum())
                feat_d = float(flags["disorder"][cerca].sum())
                feat_dr = float(flags["drug"][cerca].sum())

        return np.array(
            [
                1.0,
                feat_mu,
                feat_sigma,
                feat_count,
                feat_v,
                feat_d,
                feat_dr,
            ],
            dtype=np.float32,
        )


    def _vecinos_contexto_categoria(self, px, py, categoria):
        """
        Busca POIs reales cercanos de la misma categoría para construir
        un mini-grafo contextual.

        Retorna:
        neighbor_xy: array [N_vecinos, 2]
        neighbor_dist: array [N_vecinos]
        """

        data = self._pois_metric_por_cat.get(categoria)
        tree = self._pois_tree_por_cat.get(categoria)

        if data is None or tree is None:
            return np.empty((0, 2)), np.empty((0,))

        xy = data["xy"]

        if len(xy) == 0:
            return np.empty((0, 2)), np.empty((0,))

        point_xy = np.array([[px, py]], dtype=float)

        # Primero buscar vecinos dentro del radio contextual
        idx_radius = tree.query_radius(
            point_xy,
            r=GNN_CONTEXT_RADIUS_M,
            return_distance=False,
        )[0]

        if len(idx_radius) > 0:
            dists = np.sqrt(
                np.sum((xy[idx_radius] - point_xy[0]) ** 2, axis=1)
            )

            order = np.argsort(dists)

            idx_radius = idx_radius[order]
            dists = dists[order]

            # Tomar máximo K
            idx_final = idx_radius[:GNN_CONTEXT_K]
            dist_final = dists[:GNN_CONTEXT_K]

        else:
            idx_final = np.array([], dtype=int)
            dist_final = np.array([], dtype=float)

        # Si hay pocos vecinos, completar con k vecinos más cercanos
        if len(idx_final) < min(GNN_MIN_CONTEXT_NEIGHBORS, len(xy)):
            k = min(GNN_CONTEXT_K, len(xy))

            d, idx = tree.query(
                point_xy,
                k=k,
            )

            idx_final = idx[0]
            dist_final = d[0]

        neighbor_xy = xy[idx_final]

        return neighbor_xy, dist_final


    def _crear_edge_index_contextual(self, node_xy, device):
        """
        Crea edge_index para el mini-grafo.

        Nodo 0 = POI nuevo.
        Nodos 1..N = POIs reales cercanos.

        Se conecta:
        - POI nuevo con todos los vecinos contextuales.
        - POIs vecinos entre sí si están dentro de GNN_CONTEXT_RADIUS_M.
        """

        import torch

        n = len(node_xy)

        if n <= 1:
            return torch.empty((2, 0), dtype=torch.long, device=device)

        edges = []

        # Conectar nodo nuevo con todos los vecinos
        for j in range(1, n):
            edges.append((0, j))
            edges.append((j, 0))

        # Conectar vecinos entre sí si están cerca
        for i in range(1, n):
            for j in range(i + 1, n):
                d = np.linalg.norm(node_xy[i] - node_xy[j])

                if d <= GNN_CONTEXT_RADIUS_M:
                    edges.append((i, j))
                    edges.append((j, i))

        if not edges:
            return torch.empty((2, 0), dtype=torch.long, device=device)

        edge_index = torch.tensor(
            edges,
            dtype=torch.long,
            device=device,
        ).t().contiguous()

        return edge_index


    def _construir_ventana_contextual(self, lat, lon, categoria, anios_win):
        """
        Construye la matriz X para:
        nodo 0: POI nuevo
        nodos 1..N: POIs reales cercanos de la misma categoría

        Retorna:
        X_np: [N_nodes, LOOKBACK, 7]
        node_xy: [N_nodes, 2]
        context_info: dict
        """

        px, py = self._lonlat_to_metric_xy(lat, lon)

        neighbor_xy, neighbor_dist = self._vecinos_contexto_categoria(
            px=px,
            py=py,
            categoria=categoria,
        )

        new_xy = np.array([[px, py]], dtype=float)

        if len(neighbor_xy) > 0:
            node_xy = np.vstack([new_xy, neighbor_xy])
        else:
            node_xy = new_xy

        n_nodes = len(node_xy)

        X_np = np.zeros(
            (n_nodes, len(anios_win), len(FEAT_COLS)),
            dtype=np.float32,
        )

        for i in range(n_nodes):
            nx, ny = node_xy[i]

            for t, year in enumerate(anios_win):
                X_np[i, t, :] = self._features_xy_anio(
                    px=nx,
                    py=ny,
                    anio=year,
                )

        context_info = {
            "n_context_neighbors": int(max(0, n_nodes - 1)),
            "neighbor_distances_m": [
                round(float(d), 1) for d in neighbor_dist[:GNN_CONTEXT_K]
            ],
            "context_radius_m": GNN_CONTEXT_RADIUS_M,
            "context_k": GNN_CONTEXT_K,
        }

        return X_np, node_xy, context_info


    def _blend_positive_logspace(self, model_value, baseline_value, model_weight):
        """
        Combina dos valores no negativos en escala logarítmica.
        Evita que la predicción ignore completamente el patrón histórico local.
        """

        model_value = max(float(model_value), 0.0)
        baseline_value = max(float(baseline_value), 0.0)

        blended = np.expm1(
            model_weight * np.log1p(model_value)
            + (1.0 - model_weight) * np.log1p(baseline_value)
        )

        return float(max(blended, 0.0))
    
    def _features_punto_anio(self, lat, lon, categoria, anio):
        """
        Construye las 7 features del punto nuevo para un año dado.
        Usa la nueva definición gaussiana:
        μ = intensidad local
        σ = dispersión espacial ponderada
        """

        px, py = self._lonlat_to_metric_xy(
            lat=lat,
            lon=lon,
        )

        return self._features_xy_anio(
            px=px,
            py=py,
            anio=anio,
        )

    def pois_cercanos(self, lat, lon, radio_m=500, max_por_cat=3):
        """
        Devuelve los POIs reales cercanos al punto, de TODAS las categorías,
        con su tipo, nombre y distancia. Da contexto a la simulación:
        'hay una comisaría a 120 m y 3 bares a <300 m'.
        """
        from math import radians, sin, cos, asin, sqrt

        def haversine_m(la1, lo1, la2, lo2):
            R = 6_371_000
            dla, dlo = radians(la2 - la1), radians(lo2 - lo1)
            a = sin(dla/2)**2 + cos(radians(la1))*cos(radians(la2))*sin(dlo/2)**2
            return 2 * R * asin(sqrt(a))

        resultado = []
        for cat, g in self.pois_por_cat.items():
            dists = []
            col_nombre = "name" if "name" in g.columns else None
            for geom, (_, row) in zip(g.geometry, g.iterrows()):
                pt = geom if geom.geom_type == "Point" else geom.centroid
                d = haversine_m(lat, lon, pt.y, pt.x)
                if d <= radio_m:
                    nombre = str(row[col_nombre]) if col_nombre and pd.notna(row[col_nombre]) else cat.capitalize()
                    dists.append((d, nombre))
            dists.sort(key=lambda x: x[0])
            for d, nombre in dists[:max_por_cat]:
                resultado.append({
                    "categoria": cat, "nombre": nombre,
                    "dist_m": round(d, 1),
                })
        resultado.sort(key=lambda x: x["dist_m"])
        return resultado

    def predecir(self, lat, lon, categoria, anio_objetivo=2025):
        """
        Predice (mu, sigma) de un POI nuevo usando Gated ST-GNN.

        Mejora:
        - Ya no evalúa el punto como nodo aislado.
        - Construye un mini-grafo con POIs reales cercanos de la misma categoría.
        - Usa la ventana temporal correcta:
            para predecir 2025 usa 2022, 2023, 2024.
        - Aplica calibración logarítmica con el baseline histórico local.
        """

        model, meta, device = self._cargar_gnn(categoria)

        import torch

        X_mean = meta["X_mean"]
        X_std = meta["X_std"]
        delta_mean = meta["delta_mean"]
        delta_std = meta["delta_std"]

        # ------------------------------------------------------------
        # Ventana temporal correcta
        # ------------------------------------------------------------
        # Si anio_objetivo = 2025, usamos información hasta 2024.
        # Si anio_objetivo = 2026, usamos información observada hasta 2025.
        last_observed_year = min(anio_objetivo - 1, 2025)

        if last_observed_year < 2018 + LOOKBACK - 1:
            raise ValueError(
                f"No hay suficientes años históricos para predecir {anio_objetivo}."
            )

        anios_win = [
            last_observed_year - LOOKBACK + 1 + k
            for k in range(LOOKBACK)
        ]

        X_np, node_xy, context_info = self._construir_ventana_contextual(
            lat=lat,
            lon=lon,
            categoria=categoria,
            anios_win=anios_win,
        )

        edge_index = self._crear_edge_index_contextual(
            node_xy=node_xy,
            device=device,
        )

        def un_paso_gnn(win_np):
            """
            win_np: [N_nodes, LOOKBACK, 7]
            Retorna predicción [N_nodes, 2] en escala real.
            """

            y_base = np.log1p(
                np.clip(
                    win_np[:, -1, [IDX_MU, IDX_SIGMA]],
                    0,
                    None,
                )
            )

            xn = (win_np - X_mean) / X_std

            xt = torch.tensor(
                xn,
                dtype=torch.float32,
                device=device,
            )

            with torch.no_grad():
                out = model(xt, edge_index).cpu().numpy()

            delta = (
                out * delta_std.reshape(1, -1)
                + delta_mean.reshape(1, -1)
            )

            pred_log = y_base + delta

            real = np.expm1(
                np.clip(
                    pred_log,
                    0,
                    None,
                )
            )

            return real

        # ------------------------------------------------------------
        # Predicción autoregresiva
        # ------------------------------------------------------------
        current_year_to_predict = last_observed_year + 1

        win_np = X_np.copy()

        while True:
            base_mu_node0 = float(win_np[0, -1, IDX_MU])
            base_sigma_node0 = float(win_np[0, -1, IDX_SIGMA])

            pred_real = un_paso_gnn(win_np)

            raw_mu = float(max(pred_real[0, 0], 0.0))
            raw_sigma = float(max(pred_real[0, 1], 0.0))

            if current_year_to_predict >= anio_objetivo:
                break

            # Actualizar ventana con predicciones para todos los nodos
            nueva = win_np[:, -1, :].copy()

            nueva[:, IDX_MU] = np.clip(pred_real[:, 0], 0, None)
            nueva[:, IDX_SIGMA] = np.clip(pred_real[:, 1], 0, None)

            win_np = np.concatenate(
                [
                    win_np[:, 1:, :],
                    nueva[:, None, :],
                ],
                axis=1,
            )

            current_year_to_predict += 1

        # ------------------------------------------------------------
        # Calibración local
        # ------------------------------------------------------------

        mu_final = raw_mu
        sigma_final = raw_sigma

        self._last_gnn_context = {
            **context_info,
            "window_years": anios_win,
            "target_year": int(anio_objetivo),
            "base_mu": round(float(base_mu_node0), 4),
            "base_sigma": round(float(base_sigma_node0), 4),
            "raw_model_mu": round(float(raw_mu), 4),
            "raw_model_sigma": round(float(raw_sigma), 4),
            "final_mu": round(float(mu_final), 4),
            "final_sigma": round(float(sigma_final), 4),
            "calibrated": bool(GNN_USE_LOCAL_CALIBRATION),
            "model_weight": float(GNN_MODEL_WEIGHT),
            "edge_count": int(edge_index.shape[1]),
        }

        print("=" * 80, flush=True)
        print(
            f"[DEBUG GNN CONTEXT] categoria={categoria} target={anio_objetivo}",
            flush=True,
        )
        print(f"[DEBUG GNN CONTEXT] window_years={anios_win}", flush=True)
        print(
            f"[DEBUG GNN CONTEXT] neighbors={context_info['n_context_neighbors']} "
            f"edges={edge_index.shape[1]}",
            flush=True,
        )
        print(
            f"[DEBUG GNN CONTEXT] base_mu={base_mu_node0:.4f} "
            f"raw_mu={raw_mu:.4f} final_mu={mu_final:.4f}",
            flush=True,
        )
        print("=" * 80, flush=True)

        return max(mu_final, 0.0), max(sigma_final, 0.0)


    def _intensidad_zona_anio(self, lat, lon, categoria, anio):
        """
        Devuelve mu y sigma de la zona para un año dado usando la nueva
        definición gaussiana.
        """

        feats = self._features_punto_anio(
            lat=lat,
            lon=lon,
            categoria=categoria,
            anio=anio,
        )

        return float(feats[IDX_MU]), float(feats[IDX_SIGMA])
    
    def intensidad_ambiental_punto(self, lat, lon, anio=2024):
        """
        Intensidad histórica del punto sin depender de la categoría del POI.
        Sirve como contexto ambiental compartido para comparar bares, salud,
        educación y policía en el mismo punto.
        """

        anio = int(max(2018, min(anio, 2025)))

        px, py = self._lonlat_to_metric_xy(
            lat=lat,
            lon=lon,
        )

        feats = self._features_xy_anio(
            px=px,
            py=py,
            anio=anio,
        )

        return {
            "available": True,
            "year": anio,
            "mu": float(feats[IDX_MU]),
            "sigma": float(feats[IDX_SIGMA]),
        }


    def predecir_tabular(self, lat, lon, categoria, modelo, anio_objetivo=2025):
        """
        Predice (mu, sigma) con XGBoost o SVR para un POI nuevo.

        Los pipelines tabulares esperan:
        ["lon", "lat", "year", "mu_l1", "mu_l2", "sigma_l1", "sigma_l2"]
        """

        m_mu, m_sg = self._cargar_tabular(
            categoria=categoria,
            modelo=modelo,
        )

        anio_top = min(anio_objetivo, 2025)

        def un_paso_tabular(year, mu_l1, mu_l2, sg_l1, sg_l2):
            X = pd.DataFrame(
                [
                    {
                        "lon": lon,
                        "lat": lat,
                        "year": year,
                        "mu_l1": mu_l1,
                        "mu_l2": mu_l2,
                        "sigma_l1": sg_l1,
                        "sigma_l2": sg_l2,
                    }
                ]
            )

            print("[TABULAR PREDICT] Input listo:", flush=True)
            print(X.to_string(index=False), flush=True)

            print("[TABULAR PREDICT] Ejecutando predicción μ...", flush=True)
            raw_mu = float(np.ravel(m_mu.predict(X))[0])

            print("[TABULAR PREDICT] Ejecutando predicción σ...", flush=True)
            raw_sg = float(np.ravel(m_sg.predict(X))[0])

            # Corrección de estabilidad para XGBoost:
            # si predice una intensidad negativa, usamos el promedio histórico local.
            if modelo == "xgboost" and raw_mu < 0:
                mu_pred = float(max((mu_l1 + mu_l2) / 2.0, 0.0))

                print(
                    "[WARN TABULAR] XGBoost predicted negative μ. "
                    f"Using lag average fallback: mu_fallback={mu_pred:.6f}",
                    flush=True,
                )
            else:
                mu_pred = float(max(raw_mu, 0.0))

            sg_pred = float(max(raw_sg, 0.0))

            print("=" * 80, flush=True)
            print(
                f"[DEBUG TABULAR] categoria={categoria} | modelo={modelo} | year={year}",
                flush=True,
            )
            print("[DEBUG TABULAR] Input X:", flush=True)
            print(X.to_string(index=False), flush=True)
            print(f"[DEBUG TABULAR] raw_mu={raw_mu:.6f}", flush=True)
            print(f"[DEBUG TABULAR] raw_sigma={raw_sg:.6f}", flush=True)
            print(f"[DEBUG TABULAR] final_mu={mu_pred:.6f}", flush=True)
            print(f"[DEBUG TABULAR] final_sigma={sg_pred:.6f}", flush=True)
            print("=" * 80, flush=True)

            return mu_pred, sg_pred

        # Lags reales: intensidad de la zona en year-1 y year-2
        mu_l1, sg_l1 = self._intensidad_zona_anio(
            lat=lat,
            lon=lon,
            categoria=categoria,
            anio=anio_top - 1,
        )

        mu_l2, sg_l2 = self._intensidad_zona_anio(
            lat=lat,
            lon=lon,
            categoria=categoria,
            anio=anio_top - 2,
        )

        # Primera predicción
        mu, sigma = un_paso_tabular(
            year=anio_top,
            mu_l1=mu_l1,
            mu_l2=mu_l2,
            sg_l1=sg_l1,
            sg_l2=sg_l2,
        )

        # Autoregresivo para años futuros
        year = anio_top

        while year < anio_objetivo:
            mu_l2, sg_l2 = mu_l1, sg_l1
            mu_l1, sg_l1 = mu, sigma

            year += 1

            mu, sigma = un_paso_tabular(
                year=year,
                mu_l1=mu_l1,
                mu_l2=mu_l2,
                sg_l1=sg_l1,
                sg_l2=sg_l2,
            )

        return max(mu, 0.0), max(sigma, 0.0)

    def _cargar_tabular(self, categoria, modelo):
        """
        Carga y cachea modelos tabulares XGBoost/SVR para evitar joblib.load()
        en cada click del mapa.
        """
        import os
        import time

        key = (categoria, modelo)

        if key in self._tabular_cache:
            print(
                f"[TABULAR CACHE] Usando modelo cacheado: {modelo}/{categoria}",
                flush=True,
            )
            return self._tabular_cache[key]

        pref = "xgb" if modelo == "xgboost" else "svr"

        path_mu = f"{self.model_dir}/pipeline_{pref}_mu_{categoria}.joblib"
        path_sg = f"{self.model_dir}/pipeline_{pref}_sigma_{categoria}.joblib"

        print("=" * 80, flush=True)
        print(f"[TABULAR LOAD] modelo={modelo} categoria={categoria}", flush=True)
        print(f"[TABULAR LOAD] path_mu={path_mu}", flush=True)
        print(f"[TABULAR LOAD] path_sg={path_sg}", flush=True)

        if not os.path.exists(path_mu):
            raise FileNotFoundError(f"No existe modelo μ: {path_mu}")

        if not os.path.exists(path_sg):
            raise FileNotFoundError(f"No existe modelo σ: {path_sg}")

        t0 = time.time()
        print("[TABULAR LOAD] Cargando modelo μ...", flush=True)
        m_mu = joblib.load(path_mu)
        print(f"[TABULAR LOAD] μ cargado en {time.time() - t0:.2f}s", flush=True)

        t1 = time.time()
        print("[TABULAR LOAD] Cargando modelo σ...", flush=True)
        m_sg = joblib.load(path_sg)
        print(f"[TABULAR LOAD] σ cargado en {time.time() - t1:.2f}s", flush=True)

        self._tabular_cache[key] = (m_mu, m_sg)

        print(f"[TABULAR LOAD] OK {modelo}/{categoria}", flush=True)
        print("=" * 80, flush=True)

        return m_mu, m_sg