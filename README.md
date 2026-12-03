# Lab 4 · Relevance feedback con la regla de Rocchio (PRF)

Notebook: `04cranfield-rocchio.ipynb`

## Objetivo
Implementar **Pseudo-Relevance Feedback (PRF)** con el algoritmo de **Rocchio** sobre Cranfield, reutilizando el tf-idf y la búsqueda del lab anterior, y estudiar cómo afectan los hiperparámetros a las métricas.

## Fundamento
La consulta se reformula como

`q' = α·q + β·(1/|R|)·Σ d∈R d − γ·(1/|NR|)·Σ d∈NR d`

En PRF se asume que los *k_prf* mejores documentos son relevantes (R = top-k, NR = ∅). Aquí se toma **γ = 0** y se conservan los *M* términos de mayor peso de la nueva consulta.

## Contenido
1. Carga de datos y preprocesamiento completo (tokenización, minúsculas, stopwords, stemming) con tf-idf `LOG_SCALED`.
2. `calcular_k_relevantes`: top-k por similitud del coseno, devolviendo también los vectores de pesos.
3. `iter_rocchio` (una iteración de Rocchio) y `rocchio` (*r* iteraciones + búsqueda final).
4. `medir_prediccion`: Recall@k, Precision@k, MAP@k y nDCG@k. Se distingue **k_prf** (documentos usados como relevantes) de **k_eval** (corte de evaluación).
5. Experimentos variando un parámetro cada vez, con gráficas (`plot_experimento`): `k_prf`, `k_eval`, `r`, `M`, `α` y `β`.

## Resultados
| Parámetro | Valor elegido |
|---|---|
| α | 3 |
| β | 0.3 |
| r (iteraciones) | 2 |
| k_prf | 2 |
| k_eval | 20 |
| M | 25 |

- Las métricas mejoran hasta `r = 2` y luego se estabilizan.
- `k_eval` mayor sube todas las métricas excepto Precision@k; se eligió 20 como compromiso.
- Al ajustar α y β, Rocchio pasó de empeorar a mejorar los resultados con `r > 0`.
- Los parámetros se afinaron uno a uno, por lo que la combinación no tiene por qué ser el óptimo global.

## Requisitos
```bash
pip install ir_datasets pandas nltk matplotlib
```
