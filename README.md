# Simulación del sistema de pago de parqueaderos – Centro comercial Supercentro

Simulación de eventos discretos de tres cajeros independientes por salida (colas M/M/1 por tipo de usuario),
con análisis de estado estable, estadísticas por cajero, usuarios por tipo, comparación de escenarios,
verificación/calibración/validación y eliminación del transitorio.

## Estructura
```
simulacion_parqueadero.py   # único script: genera figuras, tablas y resultados.json
requirements.txt
figuras/                    # fig1..fig5 (.png) usadas en el informe
resultados/                 # CSV por punto del enunciado + resultados.json
informe/                    # informe en Word
```

## Ejecución
```bash
python -m venv venv && source venv/bin/activate      # (Windows: venv\Scripts\activate)
pip install -r requirements.txt
python simulacion_parqueadero.py                     # ~1 minuto; semilla fija = 2026
```

## Modelo y supuestos
| Tipo | % usuarios | Media servicio (min) | Media entre llegadas (min) |
|---|---|---|---|
| Rápido | 25 % | 1 | 3 |
| Normal | 20 % | 3 | 3 |
| Lento | 30 %* | 4 | 5 |
| Muy lento | 25 %* | 6 | 7 |

\* El enunciado solo dice que el 55 % restante es lento o muy lento; se asumió 30 % / 25 % y se hizo un análisis de sensibilidad.

- Cada usuario recibe un tipo al azar; el tiempo entre llegadas y el servicio son exponenciales con las medias de su tipo.
- Cola FIFO de un servidor por cajero (recursión de Lindley): `Wq(n) = max(0, Wq(n-1) + S(n-1) - A(n))`.
- Estado estable: media por posición de cliente sobre 900 series + media móvil (Welch), banda ±5 %.
- Réplicas: n = (1.96·s / (0.05·media))², con la desviación s del piloto.
- Escenarios: A (3 filas), B (4 filas), C (3 cajeros fila única), D (4 cajeros fila única).
- Criterio de decisión: Wq ≤ 5 min, P(Wq > 10 min) ≤ 10 %, ρ ≤ 0.85.

## Resultados clave (semilla 2026)
Ver `resultados/*.csv` y `informe/`. Escenario recomendado: **D (4 cajeros con fila única)**.
