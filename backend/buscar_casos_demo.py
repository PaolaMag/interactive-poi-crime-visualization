import os
import numpy as np
import pandas as pd

CATEGORIAS = ["bares", "salud", "educacion", "policia"]

HISTORY_CSV = "gaussian_history_all.csv"
YEAR_CONTEXT = 2024

RADIUS_M = 1200.0
BANDWIDTH_M = 600.0

# Queremos encontrar casos donde bares sea alto,
# pero policía sea bajo, y salud/educación no sean más altos que bares.
TARGET_RULE = {
    "bares": "alto",
    "policia": "bajo",
}


def distancia_m_aprox(lat1, lon1, lat2, lon2):
    lat_mean = np.radians((lat1 + lat2) / 2.0)
    dx = (lon2 - lon1) * 111_320.0 * np.cos(lat_mean)
    dy = (lat2 - lat1) * 110_540.0
    return float(np.sqrt(dx * dx + dy * dy))


def cargar_umbrales_categoria():
    umbrales = {}

    for cat in CATEGORIAS:
        path = f"{cat}_stats_2025.csv"

        if not os.path.exists(path):
            print(f"[WARN] No existe {path}")
            continue

        df = pd.read_csv(path)

        if "neighbor_mu" not in df.columns:
            print(f"[WARN] {path} no tiene neighbor_mu")
            continue

        mu = pd.to_numeric(df["neighbor_mu"], errors="coerce")
        mu = mu.replace([np.inf, -np.inf], np.nan).dropna()
        mu = mu[mu >= 0]

        p33, p66 = np.percentile(mu, [33, 66])

        umbrales[cat] = {
            "p33": float(p33),
            "p66": float(p66),
        }

        print(
            f"[OK] {cat}: p33={p33:.2f}, p66={p66:.2f}, "
            f"mean={mu.mean():.2f}"
        )

    return umbrales


def clasificar(mu, p33, p66):
    if mu > p66:
        return "alto"
    if mu > p33:
        return "medio"
    return "bajo"


def contexto_categoria(df_cat, lat, lon):
    rows = []

    for _, row in df_cat.iterrows():
        d = distancia_m_aprox(
            lat1=lat,
            lon1=lon,
            lat2=float(row["lat"]),
            lon2=float(row["lon"]),
        )

        if d <= RADIUS_M:
            rows.append(
                {
                    "dist_m": d,
                    "mu": max(float(row["mu"]), 0.0),
                    "sigma": max(float(row["sigma"]), 0.0),
                }
            )

    # Si no hay cercanos dentro del radio, usa los 8 más cercanos.
    if not rows:
        nearest = []

        for _, row in df_cat.iterrows():
            d = distancia_m_aprox(
                lat1=lat,
                lon1=lon,
                lat2=float(row["lat"]),
                lon2=float(row["lon"]),
            )

            nearest.append(
                {
                    "dist_m": d,
                    "mu": max(float(row["mu"]), 0.0),
                    "sigma": max(float(row["sigma"]), 0.0),
                }
            )

        nearest = sorted(nearest, key=lambda x: x["dist_m"])
        rows = nearest[:8]

    if not rows:
        return 0.0, 0.0, 0, None

    d = np.array([r["dist_m"] for r in rows], dtype=float)
    mu = np.array([r["mu"] for r in rows], dtype=float)
    sigma = np.array([r["sigma"] for r in rows], dtype=float)

    weights = np.exp(-0.5 * (d / BANDWIDTH_M) ** 2)
    weight_sum = weights.sum()

    if weight_sum <= 1e-12:
        context_mu = float(mu.mean())
        context_sigma = float(sigma.mean())
    else:
        context_mu = float(np.sum(weights * mu) / weight_sum)
        context_sigma = float(np.sum(weights * sigma) / weight_sum)

    return context_mu, context_sigma, len(rows), float(d.min())


def score_case(result):
    """
    Score alto = mejor caso para demo.
    Buscamos:
      bares alto,
      policia bajo,
      y diferencia clara entre bares y policia.
    """

    mu_bares = result["bares_mu"]
    mu_policia = result["policia_mu"]

    risk_bares = result["bares_risk"]
    risk_policia = result["policia_risk"]

    score = 0.0

    if risk_bares == "alto":
        score += 100.0

    if risk_policia == "bajo":
        score += 100.0

    # Queremos diferencia fuerte entre bares y policía.
    score += max(mu_bares - mu_policia, 0.0)

    # Penalizar si policía sale alto.
    if risk_policia == "alto":
        score -= 150.0

    # Salud y educación pueden ser medio/alto, pero no queremos que oculten el contraste.
    if result["salud_risk"] == "alto":
        score -= 10.0

    if result["educacion_risk"] == "alto":
        score -= 10.0

    return score


def main():
    if not os.path.exists(HISTORY_CSV):
        raise FileNotFoundError(f"No existe {HISTORY_CSV}")

    umbrales = cargar_umbrales_categoria()

    hist = pd.read_csv(HISTORY_CSV)

    hist = hist[hist["year"] == YEAR_CONTEXT].copy()

    for col in ["lat", "lon", "mu", "sigma"]:
        hist[col] = pd.to_numeric(hist[col], errors="coerce")

    hist = hist.dropna(subset=["categoria", "lat", "lon", "mu", "sigma"])

    by_cat = {
        cat: hist[hist["categoria"] == cat].copy()
        for cat in CATEGORIAS
    }

    # Candidatos:
    # usar puntos de bares con μ alto porque queremos encontrar zonas buenas para demo.
    bares = by_cat["bares"].copy()
    bares = bares.sort_values("mu", ascending=False)

    candidatos = []

    # Tomamos los 150 bares históricos más intensos.
    for _, row in bares.head(150).iterrows():
        candidatos.append(
            {
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "source": "high_bar_poi",
                "source_mu": float(row["mu"]),
                "source_name": str(row.get("name", "")),
            }
        )

    # Agregamos pequeñas variaciones alrededor de cada candidato
    # para encontrar puntos cercanos donde el contraste sea más claro.
    offsets = [
        (0.0, 0.0),
        (0.002, 0.0),
        (-0.002, 0.0),
        (0.0, 0.002),
        (0.0, -0.002),
        (0.002, 0.002),
        (-0.002, -0.002),
    ]

    expanded = []

    for c in candidatos:
        for dlat, dlon in offsets:
            expanded.append(
                {
                    **c,
                    "lat": c["lat"] + dlat,
                    "lon": c["lon"] + dlon,
                }
            )

    resultados = []

    for c in expanded:
        out = {
            "lat": c["lat"],
            "lon": c["lon"],
            "source": c["source"],
            "source_mu": c["source_mu"],
            "source_name": c["source_name"],
        }

        valido = True

        for cat in CATEGORIAS:
            df_cat = by_cat[cat]

            context_mu, context_sigma, n_context, min_dist = contexto_categoria(
                df_cat=df_cat,
                lat=c["lat"],
                lon=c["lon"],
            )

            if cat not in umbrales:
                valido = False
                break

            p33 = umbrales[cat]["p33"]
            p66 = umbrales[cat]["p66"]
            risk = clasificar(context_mu, p33, p66)

            out[f"{cat}_mu"] = round(context_mu, 2)
            out[f"{cat}_risk"] = risk
            out[f"{cat}_n"] = n_context
            out[f"{cat}_min_dist"] = None if min_dist is None else round(min_dist, 1)

        if not valido:
            continue

        out["score"] = round(score_case(out), 2)
        resultados.append(out)

    df_out = pd.DataFrame(resultados)

    df_out = df_out.sort_values("score", ascending=False)

    cols = [
        "score",
        "lat",
        "lon",
        "bares_mu",
        "bares_risk",
        "salud_mu",
        "salud_risk",
        "educacion_mu",
        "educacion_risk",
        "policia_mu",
        "policia_risk",
        "bares_min_dist",
        "policia_min_dist",
        "source_name",
    ]

    df_out = df_out[cols]

    print("\nTOP 30 casos recomendados para demo:")
    print(df_out.head(30).to_string(index=False))

    output = "casos_demo_contraste.csv"
    df_out.to_csv(output, index=False)

    print(f"\n[OK] Guardado: {output}")


if __name__ == "__main__":
    main()