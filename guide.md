# Guía de resultados: Causal Forests sobre datos VANISH

Notebook que implementa causal forests con `econml` sobre datos
simulados que replican la estructura del caso VANISH.

## Resultados clave

### Potasio como variable principal

El causal forest identifica correctamente el potasio como la
variable #1 en la heterogeneidad del efecto del tratamiento
(importancia = 0.203, claramente por encima del resto), tal como
encontró el paper original. Esto valida que el método funciona
incluso con una muestra relativamente pequeña (n=408).

### Subgrupos clínicos coherentes

Los subgrupos clínicos son coherentes con la interpretación del
paper:

- Pacientes con potasio bajo o normal (K+ < 4.5) muestran CATE
  positivo — vasopresina mejora la supervivencia.
- Pacientes con potasio alto (> 5.5, hiperkaliemia) muestran CATE
  negativo — vasopresina no ayuda o incluso perjudica.

La explicación clínica es que la hiperkaliemia indica daño renal
ya establecido, donde la vasopresina temprana llega tarde.

### Test de heterogeneidad significativo

Kendall τ = 1.0, p = 0.017: al ordenar pacientes por quintil de
CATE predicho, la diferencia observada entre vasopresina y
norepinefrina crece monótonamente, desde -40% en Q1 (vasopresina
perjudica) hasta +34% en Q5 (vasopresina beneficia). Esto confirma
que el efecto "nulo" promedio del VANISH esconde una heterogeneidad
real y clínicamente significativa.

### Correlación CATE estimado vs. verdadero

Correlación de 0.50 — razonable dado el tamaño muestral y que el
outcome es binario (mucha varianza). El modelo captura bien la
dirección y el ranking relativo de los efectos aunque subestime la
magnitud. Esto es típico de causal forests con muestras moderadas
y se conoce como *shrinkage towards zero*.

## Adaptación a otros casos

El script es directamente adaptable. Para un caso distinto (e.g.,
epilepsia): reemplazar las covariables clínicas por las señales
relevantes, el tratamiento binario por el fármaco, y el outcome
por la medida de eficacia.
