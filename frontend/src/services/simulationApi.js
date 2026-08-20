import axios from 'axios';

export const API = 'http://localhost:8000';

export async function obtenerPoisReferencia() {
  const { data } = await axios.get(`${API}/pois_referencia`);
  return data.pois || [];
}

export async function obtenerHistorialCampanas({ categoria, anio }) {
  const { data } = await axios.get(`${API}/historial_campanas`, {
    params: { categoria, anio },
  });

  return data;
}

export async function comparar4Categorias({ lat, lon, modelo, anio }) {
  const { data } = await axios.post(`${API}/comparar_4_categorias`, {
    lat: Number(lat),
    lon: Number(lon),
    modelo,
    anio: Number(anio),
  });

  return data;
}