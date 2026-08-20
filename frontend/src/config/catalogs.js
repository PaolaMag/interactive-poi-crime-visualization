import {
    Beer,
    Hospital,
    GraduationCap,
    Shield,
  } from 'lucide-react';
  
  export const CATEGORIAS = {
    bares: {
      label: 'Bars / nightlife',
      color: '#7c3aed',
      soft: '#ede9fe',
      icon: Beer,
      short: 'Bar',
    },
    salud: {
      label: 'Health facilities',
      color: '#0891b2',
      soft: '#cffafe',
      icon: Hospital,
      short: 'Health',
    },
    educacion: {
      label: 'Educational facilities',
      color: '#d97706',
      soft: '#fef3c7',
      icon: GraduationCap,
      short: 'Education',
    },
    policia: {
      label: 'Police stations',
      color: '#1d4ed8',
      soft: '#dbeafe',
      icon: Shield,
      short: 'Police',
    },
  };
  
  export const CATEGORIAS_ORDEN = [
    'bares',
    'salud',
    'educacion',
    'policia',
  ];
  
  export const MODELOS = {
    gnn: 'Gated ST-GNN',
    xgboost: 'XGBoost',
    svr: 'SVR',
  };
  
  export const RIESGO = {
    bajo: { color: '#10b981', txt: 'Low' },
    medio: { color: '#f59e0b', txt: 'Medium' },
    alto: { color: '#f43f5e', txt: 'High' },
  };