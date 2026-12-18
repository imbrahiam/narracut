# Ensayos iniciales de NarraCut

Registro histórico. Para el flujo de producción actual consulta [Audio](AUDIO.md).

[Flujo actual de escucha por fragmentos, edición de voz, QA y AUP4](AUDIO.md).

Prototipo local para editar un WAV de narración con un agente que pueda oír archivos. El agente decide las tomas y el programa monta audio PCM16 desde el original. Se necesita Python 3.12 y uv. Los WAV y las sesiones son locales y quedan fuera de Git.

## Prueba de Juego de la Selva

Las dos copias en data/training coinciden byte por byte con las fuentes. El crudo dura 13 010,571 s y el limpio 9 028,911 s. La diferencia neta de 3 981,660 s (30,6 %) no es un objetivo para otras obras.

- En 00:00:45,25–00:00:59,34 del crudo, el narrador se corrige de «le pregunta» a «les pregunta». En work/before.wav y work/example/edit.wav se puede comparar la edición de prueba. Conserva el nivel original y reduce 14,09 s a 9,60 s. Los cortes están en work/example/review.json.
- En 02:08:55 del limpio, «El criador recibió un brutal impacto» procede de aproximadamente 03:06:16 del crudo. El comentario anterior sobre los chunin proviene de alrededor de 03:10:32. La escucha confirma que hay reordenación. También se conservan vacilaciones expresivas.
- En el limpio aparecen 6 183 102 valores de muestra en los extremos PCM16 entre ambos canales, frente a 4 en el crudo. Investigar saturación y medir sonoridad y pico verdadero antes de decidir el máster. No aplicar automáticamente la diferencia de RMS como ganancia.

## Reproducir el análisis

Desde esta carpeta ejecutar en orden

```sh
uv sync --locked
uv run python -m narracut.analysis.profile_pair
uv run python -m narracut.analysis.anchors
uv run python -m unittest
```

reports/profile.json mide RMS y pausas en el canal izquierdo en ventanas de 20 ms, pico y extremos en ambos canales. Los umbrales absolutos dependen de la ganancia. Una pausa detectada puede contener voz baja.

reports/anchors.csv busca cada segundo completo del limpio en todo el crudo por similitud espectral. De 9 028 ventanas, 7 151 pasan el filtro heurístico de similitud y coherencia local. Las demás quedan sin resolver. Incluso una coincidencia aceptada puede confundir tomas. La cifra no mide precisión editorial. No usar las anclas directamente como cortes.

## Operación

Leer [.agents/skills/narracut/SKILL.md](../.agents/skills/narracut/SKILL.md). La sesión work/raw ya está inicializada. Para una fuente nueva, sustituir la ruta y el nombre de sesión.

```sh
uv run python -m narracut init work/nueva /ruta/narracion.wav
uv run python -m narracut status work/nueva
uv run python -m narracut clip work/nueva 0
# Escuchar y completar review.json para todos los bloques.
uv run python -m narracut render work/nueva
```

El render verifica SHA-256, cobertura declarada, intervalos y duración. Aplica fundidos de 3 ms en bordes de edición. Evitar cortar fonemas. La salida es WAV PCM16 con canales y frecuencia originales. La herramienta no llama a un modelo ni acredita por sí sola la escucha. El agente necesita un medio para recibir audio real. El modo sequence permite repetir material y omitirlo, por lo que exige revisión editorial.

## Siguiente validación

1. Etiquetar casos por tipo con audio previo y posterior. Reservar pasajes sin consultar y después otra obra completa para prueba independiente.
2. Añadir transcripción local con tiempos de palabra e índice de frases repetidas a distancia. Si existe guion, alinearlo para resolver orden y detectar omisiones. Conservar referencias al audio de cada intento.
3. Pedir al agente una edición sin acceso al limpio. Comparar después selección de tomas, palabras perdidas, repeticiones, orden, pausas y uniones audibles. Registrar errores por hora y desacuerdos por categoría. Escuchar cada discrepancia.
4. Automatizar una segunda revisión integral de la versión renderizada, con historial por hash, control de uniones y bloqueo de entrega ante dudas o errores críticos. Medir estabilidad repitiendo el ensayo.
5. Exponer la misma herramienta por MCP cuando el flujo esté validado. Ampliar a múltiples fuentes y Audacity después.

## Contexto editorial y transcripción local

Para conservar intentos y obtener tiempos por palabra en Apple Silicon, consulta [Transcripción literal en español sin API](AUDIO.md#transcripción-literal-en-español-sin-api). Incluye exportación SRT y una segunda pasada sobre posibles omisiones.

El índice de Whisper del crudo se encuentra en work/raw/asr-v2. Funciona con whisper-cli de whisper.cpp y el modelo multilingüe [small Q5_1](https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin), ya instalado en work/models/small.bin. SHA-256 del modelo `ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb`. La caché se separa por huellas del audio y del modelo. Se puede interrumpir y reanudar.

```sh
uv run python -m narracut.asr.transcribe work/raw --full
uv run python -m narracut.asr.context scan work/raw
uv run python -m narracut.asr.context find work/raw "Bruno" "llamaremos"
uv run python -m narracut clip work/raw 287
uv run python -m narracut.asr.context shows "Death Note"
uv run python -m narracut.asr.context episodes 40 "Light Yagami" "high school" "death"
```

Sin --full se muestrea inicio, centro y cierre. Los tiempos de segmento son aproximados y los bordes se solapan. No contar dos transcripciones de un mismo instante como repetición del narrador. La transcripción no cambia los estados de escucha.

La detección local requiere tres grupos de indicios, incluido título o protagonista. Las escenas exigen todos sus grupos de indicios en 90 segundos. Se conserva la ventana más corta por patrón. Los grupos de palabras están en references. El primer perfil cubre escenas seleccionadas de Jungle Juice. Una obra desconocida requiere investigación del agente. Las consultas opcionales de anime usan [TVmaze](https://www.tvmaze.com/api), con atribución CC BY-SA. El agente selecciona la adaptación y aporta términos en inglés. El buscador exige dos pistas y devuelve fuentes candidatas. Las sinopsis pueden faltar. El audio y las transcripciones permanecen locales en estos comandos.

### Resultados del ensayo

El crudo abarca la apertura del [episodio 1](https://www.webtoons.com/en/action/jungle-juice/episode-1/viewer?title_no=2480&episode_no=1) y termina la narración en el [episodio 30](https://www.webtoons.com/en/action/jungle-juice/episode-30/viewer?title_no=2480&episode_no=30). Contraste adicional en el cierre del episodio 29 con la solicitud de gafas especiales. No se verificó la continuidad de todos los capítulos. Las coincidencias de work/raw/context.json son propuestas, sin autorización automática de cortes.

El narrador introduce a Bruno cerca de 00:52:51 y conserva el apodo en el limpio. La referencia a los rangos de Naruto tampoco cambia la obra principal. En work/ch30.wav y work/montage30/edit.wav se puede comparar una segunda prueba de edición asistida por el limpio, con decisiones en work/montage30/review.json. No es una prueba a ciegas.

La revisión de 101 títulos de videos, 16 directos y 31 listas públicas de @beneyyami no identificó de forma concluyente el video correspondiente. La comparación de estilo usa el WAV limpio local.

## Producción audiovisual

Consultar [fases, controles y piloto de Zombie cajas](ROADMAP.md). El prototipo de WEBTOON indexa capítulos candidatos y prepara hojas numeradas de imágenes bajo demanda.

Ver [fuentes, búsqueda y recorte de viñetas](VISUAL.md) para el flujo de descarga directa y revisión.

## Prioridad actual · voz

Completar la escucha y validación de audio antes de incorporar AUP4 y montaje visual. Para cada sesión inicializada con el índice de transcripción completo, ejecutar desde la raíz

```sh
uv run python -m narracut.review.preflight work/raw
uv run python -m narracut clip work/raw 134
```

Las pistas están en cues.json y aparecen en clip. Se detectan grupos de 3 o 6 palabras cercanas y de 6 palabras en un intervalo de hasta 5 minutos. Los tiempos se estiman dentro de cada segmento ASR. Las pausas se miden por ventanas de 10 ms bajo −42 dBFS en ambos canales durante un mínimo de 300 ms. Los umbrales se eligieron para esta prueba. Revisar el 100 % del audio, incluidas las zonas sin alertas. El detector omite intentos que no llegaron a la transcripción.

Una vez aprobados los bloques y generado edit.wav, usar una carpeta de salida nueva para cada versión. El siguiente ejemplo supone una sesión llamada toma con su montaje generado.

```sh
uv run python -m narracut.audio.master work/toma/edit.wav work/toma/voice.wav
uv run python -m narracut.audio.edit_map work/toma
```

master.py usa audio a 48 kHz, comprime con canales enlazados si la entrada está por debajo de −15 LUFS y permite omitir esa etapa con --no-compression. Es una regla inicial. Verificar por escucha si la dinámica requiere compresión. Exporta PCM24, mide otra vez y exige −18 LUFS ±0,2, pico verdadero máximo −2 dBTP y duración idéntica en muestras. El registro voice.json contiene huellas y parámetros. timeline.csv usa intervalos de muestras con extremo final exclusivo. Para un extracto usar --origin con su posición en segundos en el archivo padre.

### Ensayo de Jungle Juice

Se escuchó el intervalo 5993,510–6134,050 s del crudo. work/blind2/edit.wav es la primera versión revisada antes de consultar el limpio para este tramo. work/delivery/voice.wav incorpora la comparación posterior y la nivelación. Se escuchó completa la versión de entrega. El origen del mapa es 5993,51 s. Las anotaciones de review.json son relativas a work/pilot-raw.wav.

Conservar la frase de regreso a la historia tras el aparte del saqueo y la vacilación irónica final. Descartar los arranques fallidos de «así mañana» y la toma truncada de Cinderella. Comprobar siempre el sentido en otros pasajes. La prueba no implica que el archivo largo haya sido escuchado y aprobado por completo.
