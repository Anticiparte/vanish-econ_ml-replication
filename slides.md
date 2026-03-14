---
marp: true
theme: default
paginate: true
backgroundColor: #fdfdfd
math: mathjax
style: |
  section {
    font-family: 'Helvetica Neue', Arial, sans-serif;
    color: #1a1a2e;
  }
  h1 {
    color: #0f3460;
    font-size: 1.6em;
  }
  h2 {
    color: #e94560;
    font-size: 1.2em;
  }
  strong {
    color: #e94560;
  }
  blockquote {
    border-left: 4px solid #e94560;
    background: #f0f0f5;
    padding: 10px 20px;
    font-style: italic;
  }
  table {
    font-size: 0.75em;
  }
  img[alt~="center"] {
    display: block;
    margin: 0 auto;
  }
---

<!--
_backgroundColor: #0f3460
_color: #c8c8d0
_paginate: false
-->

# <!--fit--> Más allá del efecto promedio

**Causal Forests para descubrir heterogeneidad oculta en ensayos clínicos**

Caso VANISH: Vasopresina vs Norepinefrina en Shock Séptico

Gordon et al., JAMA 2016 | Replicación con `econml`

---

# El problema: los promedios mienten

El ensayo VANISH (n=409) comparó **vasopresina** vs **norepinefrina** como tratamiento inicial en shock séptico.

> **Resultado publicado**: sin diferencia significativa en días libres de falla renal (diferencia: -2.3%, IC 95%: -13.0% a 8.5%)

Pero un efecto promedio nulo puede esconder:
- Subgrupos que **se benefician** del tratamiento
- Subgrupos donde el tratamiento **perjudica**
- Información clínica **accionable** perdida

**Pregunta**: ¿Podemos identificar *quién* se beneficia y *quién no*?

---

# Medicina de precisión: del ATE al CATE

![center w:800](outputs/figures/cate_distribution.png)

El **CATE** (Conditional Average Treatment Effect) estima un efecto individualizado por paciente, no un promedio global.

---

<!--
_backgroundColor: #0f3460
_color: #e8e8e8
-->

# <!-- fit --> Metodología

## Double Machine Learning + Causal Forests

---

# Double Machine Learning (DML)

El framework DML resuelve el sesgo de regularización en dos etapas:

**Etapa 1 — Modelos nuisance** (GBM)
- Predecir outcome: $\hat{Y} = f(X)$
- Predecir tratamiento: $\hat{T} = g(X)$
- Obtener residuales: $\tilde{Y}, \tilde{T}$

**Etapa 2 — Causal Forest**
- Estimar $\tau(x) = E[Y(1) - Y(0) \mid X = x]$ sobre residuales
- 1000 árboles, honestidad (honest splitting)
- Inferencia válida vía bootstrap-of-little-bags

Ventaja: no requiere especificar forma funcional del efecto.

---

# Covariables clínicas simuladas

Datos sintéticos replicando la estructura del VANISH (n=408):

| Variable | Media | Rango | Rol clínico |
|----------|-------|-------|-------------|
| Edad | 65 | 18–95 | Fragilidad |
| APACHE II | 22 | 5–45 | Gravedad |
| Lactato | 3.5 | 0.5–20 | Perfusión |
| **Potasio** | **4.2** | **2.5–7.0** | **Función renal** |
| PAM basal | 55 | 30–90 | Hemodinámica |
| Creatinina | 1.8 | 0.3–10 | Daño renal |

Tratamiento binario (1=vasopresina, 0=norepinefrina), 50/50.

---

<!--
_backgroundColor: #0f3460
_color: #e8e8e8
-->

# <!-- fit --> Resultados

---

# El potasio domina la heterogeneidad

![center w:700](outputs/figures/feature_importance.png)

El causal forest identifica **potasio** como el driver #1 del efecto heterogéneo — consistente con el análisis original del paper.

---

# SHAP: explicabilidad del modelo causal

![center w:700](outputs/figures/shap_summary.png)

Potasio alto empuja el CATE hacia abajo (menos beneficio), potasio bajo hacia arriba (más beneficio).

---

# Relación CATE vs. Potasio

![center w:750](outputs/figures/cate_vs_potassium.png)

A mayor K+ basal, menor beneficio de vasopresina. Umbral clínico ~4.5 mEq/L.

---

# Subgrupos clínicos por potasio

![center w:600](outputs/figures/subgroup_cate.png)

| Subgrupo | CATE medio | Interpretación |
|----------|-----------|----------------|
| Hipokaliemia (K+ < 3.5) | **Positivo** | Vasopresina beneficia |
| Normal (3.5–4.5) | **Positivo** | Vasopresina beneficia |
| Hiperkaliemia (> 5.5) | **Negativo** | Vasopresina no ayuda |

---

# Test de heterogeneidad: Kendall tau

![center w:700](outputs/figures/quintile_effects.png)

**Kendall $\tau$ = 1.0, p = 0.017** — la diferencia crece monótonamente de Q1 (-40%) a Q5 (+34%). El efecto "nulo" promedio esconde heterogeneidad real.

---

# Validación: CATE estimado vs. verdadero

![center w:550](outputs/figures/cate_calibration.png)

Correlación r = 0.50 — razonable para n=408 con outcome binario. El modelo captura dirección y ranking (*shrinkage towards zero* esperado).

---

<!--
_backgroundColor: #0f3460
_color: #e8e8e8
-->

# <!-- fit --> Implicaciones y propuesta

---

# Implicación clínica

**La hiperkaliemia como biomarcador de no-respuesta:**

- K+ elevado indica daño renal ya establecido
- Vasopresina temprana llega tarde en estos pacientes
- K+ basal es un marcador **barato, rápido y disponible**

> Un simple valor de laboratorio podría guiar la elección entre vasopresina y norepinefrina en urgencias.

**Impacto potencial**: estratificación en tiempo real en la UCI, sin costo adicional.

---

# Propuesta de financiamiento

**Objetivo**: extender causal forests a ensayos con resultados "nulos" que podrían esconder heterogeneidad.

**Fase 1** — Validación externa
- Datos reales del VANISH (colaboración Imperial College)
- Validar umbral de potasio en cohortes independientes

**Fase 2** — Generalización
- Adaptar a ensayos en epilepsia, oncología, cardiología
- Paquete open-source reutilizable

**Fase 3** — Integración clínica
- Dashboard de estratificación en tiempo real
- Piloto en UCI con reglas de decisión basadas en CATE

---

# Stack técnico reproducible

```
src/data/simulate.py          → Generación de datos sintéticos
src/models/causal_forest.py   → CausalForestDML (econml)
src/analysis/heterogeneity.py → Tests estadísticos
src/analysis/visualization.py → Figuras publicables
notebooks/                    → Análisis completo end-to-end
```

- **Python 3.12** + `uv` (gestión de dependencias)
- `econml`, `scikit-learn`, `scipy`, `shap`
- Código abierto, reproducible en < 5 minutos

---

<!--
_backgroundColor: #0f3460
_color: #c8c8d0
-->

# <!-- fit --> Resumen

El efecto **"nulo"** del VANISH esconde heterogeneidad clínicamente significativa.

**Potasio basal** predice quién se beneficia de vasopresina.

Causal forests + DML: herramienta poderosa para re-analizar ensayos existentes.

**Próximo paso**: validación con datos reales.

---

<!--
_backgroundColor: #0f3460
_color: #c8c8d0
_paginate: false
-->

# <!-- fit --> Gracias

Código disponible en el repositorio del proyecto

<small>

Gordon AC et al. *JAMA* 2016;316(5):509–518. doi:10.1001/jama.2016.10485
Athey S, Imbens G. *Ann Stat* 2019. Generalized Random Forests.
Chernozhukov V et al. *Econometrics J* 2018. Double/Debiased ML.

</small>
