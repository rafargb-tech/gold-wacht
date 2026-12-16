# Cambios

## v1.3 · 16-dic-2026
- Actualización diaria (lunes a viernes, 21:17 Cancún): precio del último cierre y variación desde el viernes.
- Lectura provisional de la semana en curso junto a la oficial (cierre del viernes), con columna "Hoy (provisional)" por componente.
- Los gráficos y el backtest solo se regeneran con cada cierre semanal; Discord solo envía la lectura oficial del sábado.

## v1.2 · 14-dic-2026
- Flujos ETF: suma de las toneladas de GLD y GLDM (SPDR, GLDM desde 2018), descargadas automáticamente de la misma fuente. Backtest prácticamente igual: 6,5% al año, caída máxima −28,9%, 48 operaciones, 44% de acierto (v1.1: 6,4%, −28,9%, 49, 45%).

## v1.1 · 14-dic-2026
- Diseño SoyRGB: fondo negro, franja naranja→rojo, logo, tipografías Space Grotesk, Inter y JetBrains Mono.
- Icono (i) con explicación al pasar el ratón (o al tocar en el móvil) en cada componente, en el régimen, en la brecha, en cada gráfico y en la tabla del backtest.
- Contador de versión en la cabecera, en el pie, en `gold_watch.json` y en el mensaje de Discord.
- Números en formato español. Lectura con forma además de color (▲ a favor, ▼ en contra, ● neutral).

## v1.0 · 14-dic-2026
- Panel automático: 6 componentes, régimen, brecha frente al modelo 2006-2021, backtest desde 2009 y publicación semanal con GitHub Actions.
