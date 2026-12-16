# Gold Watch · panel de fase del oro · v1.3

Panel automático y de código abierto que lee la **fase del oro** con 6 componentes. Es **contexto, no señal de entrada**.

Cada día hábil, tras el cierre de Nueva York, GitHub Actions descarga los datos y publica en GitHub Pages el precio del último cierre y una **lectura provisional** de la semana en curso. La **lectura oficial** es la del cierre del viernes, que es la que usa el backtest. No hay que tocar nada a mano.

| Componente | Fuente | Regla (fijada antes de ver resultados) |
|---|---|---|
| Tendencia | SPDR (GLD) | por encima o por debajo de la media de 40 semanas |
| Dólar amplio | FRED DTWEXBGS | baja = a favor, sube = en contra (13 s, 1 s de retraso) |
| Tipo real 10a | FRED DFII10 | solo cuenta si su beta móvil de 104 s es significativa (t < −2) |
| Posicionamiento | CFTC COT 088691 | z-score de 156 s del neto de managed money: > 1,5 en contra; < −1,5 a favor |
| Flujos ETF | SPDR (toneladas de GLD + GLDM) | entradas o salidas en 13 s (1 s de retraso) |
| Bancos centrales | FMI (reservas declaradas) | compras de 6 meses frente a su media de 5 años (2 meses de retraso) |

Además, el panel muestra el **régimen** (qué explica hoy el oro: R² y t del tipo real y del dólar) y la **brecha** frente al modelo macro de 2006-2021.

**Backtest (2009-2026, semanal sobre GLD, con costes):** Gold Watch 6,5% al año, caída máxima −28,9%, 48 operaciones, 44% de acierto, ganancia/pérdida 3,7. Comprar y mantener: 7,6% al año y −44,7%. La puntuación **no predice** la rentabilidad. Sirve para leer el contexto y recortar caídas.

## Puesta en marcha (una sola vez)
1. Repositorio: `rafargb-tech/gold-wacht` (público).
2. **Settings → Pages →** *Deploy from a branch* → rama `main`, carpeta `/docs` → Save. El panel quedará en `https://rafargb-tech.github.io/gold-wacht/`.
3. **Settings → Actions → General →** *Workflow permissions* → **Read and write permissions** → Save.
4. Opcional, en **Settings → Secrets and variables → Actions**:
   - `FRED_API_KEY`: usa la API oficial de FRED, que da menos fallos desde servidores. Puedes reutilizar la del Market Tracker.
   - `GOLDWATCH_DISCORD_WEBHOOK`: si quieres el resumen semanal en un canal de Discord.
5. **Actions → Gold Watch semanal → Run workflow** para la primera ejecución. A partir de ahí corre solo cada sábado a las 07:17 de Cancún.

## Robustez
- Si una fuente falla, el script usa la última copia buena, guardada en la caché privada de GitHub Actions (no se publica en el repositorio), y lo indica en el pie del panel ("caché").
- Solo publica semanas cerradas: la lectura es la del último viernes con datos.
- El histórico publicado (`docs/historico.csv`) no incluye las series en bruto de SPDR, cuyas condiciones prohíben redistribuirlas. Solo lleva valores derivados y las señales.

## Ejecución local
```
pip install -r requirements.txt
python gold_watch.py      # genera docs/index.html, docs/gold_watch.json, docs/historico.csv y los gráficos
```

Rafa González Bautista · @rafauskiv · Cazadores del Profit. No es asesoramiento financiero.
