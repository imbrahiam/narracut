# Voz larga en NarraCut

## Escucha local y límites

El WAV de origen se conserva. Desde la raíz del proyecto con Python 3.12, uv y FFmpeg disponibles, prepara fragmentos sin red.

```sh
uv run python -m narracut init work/toma /ruta/voz.wav
uv run python -m narracut.review.preflight work/toma
uv run python -m narracut.review.packets /ruta/voz.wav work/packets
```

El manifiesto packets.json agrupa la escucha por SHA-256, formato y duración. Cada bloque editorial de 45 s se divide en 23 y 22 s con hasta 2 s de contexto por lado. El último bloque se recorta al final real. Usa un MP3 mono a 16 kHz por petición independiente. Adjuntar varios turnos con historial de audio puede volver a alcanzar el límite combinado. Para probar un proveedor nuevo comienza con `--seconds 1` y sube gradualmente. Se observaron falsos avisos de palabras cortadas cerca del segundo 30 en peticiones largas. La compresión reduce bytes, mientras que la duración y la repetición del contexto afectan al consumo de tokens.

Las coordenadas start y stop delimitan el núcleo en muestras de origen con fin exclusivo. origin y end incluyen contexto. Para una marca de t segundos del MP3 calcula `origin + round(t * rate)`. Comprueba la onda y ambos canales del original antes de editar. Los MP3 son copias de escucha. Los tiempos señalados por el modelo son aproximados. Los primeros ensayos con FFmpeg añadían 529 muestras de retardo a 16 kHz. Las nuevas copias usan un codificador VBR y packets.py verifica la duración al decodificar.

## Transcripción literal en español sin API

En un Mac con Apple Silicon usa [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) mediante [MLX Audio](https://github.com/Blaizzy/mlx-audio). La descarga inicial necesita red. Después literal.py y check_gaps.py trabajan en el Mac con el audio local. Ambas variantes usan español explícito, modo verbatim y tiempos por palabra. El modo clean puede quitar precisamente las repeticiones que interesan.

Para instalar en otro Mac con uv, crea un entorno aparte y descarga el modelo elegido. En esta máquina ambos están en work/models.

```sh
uv venv work/asr-lab/env --python 3.12
uv pip install --python work/asr-lab/env/bin/python mlx-audio==0.6.12 soundfile==0.14.0 scipy==1.18.1
work/asr-lab/env/bin/hf download mlx-community/cohere-transcribe-2.0-8bit --revision 062c60e1cbad7fdb2591235b569fb8ba6b709f8b --local-dir work/models/cohere-transcribe-2.0-8bit
work/asr-lab/env/bin/hf download mlx-community/cohere-transcribe-2.0-nano-8bit --revision a672c2ff33b580749bd81473b4526a1a0b021e9f --local-dir work/models/cohere-transcribe-2.0-nano-8bit
```

En una sesión inicializada con el mismo WAV, añade `--job` para generar también el índice que consumen context.py y preflight.py. Para un máster independiente, omite esa opción. El directorio impreso al iniciar identifica la fuente, los pesos, la configuración y la versión de MLX Audio. Repite el mismo comando para reanudar una ejecución interrumpida.

```sh
PY=work/asr-lab/env/bin/python
MODELO=work/models/cohere-transcribe-2.0-nano-8bit
"$PY" -m narracut.asr.literal /ruta/voz.wav "$MODELO" work/toma/literal --job work/toma
# Sustituye ID por el identificador que imprimió literal.py.
DIR=work/toma/literal/ID
"$PY" -m narracut.asr.check_gaps "$DIR/transcript.json" "$MODELO" --tight
"$PY" -m narracut.asr.check_gaps "$DIR/transcript.json" work/models/cohere-transcribe-2.0-8bit --compare "$DIR/gaps-v1-f2f6c7d47702/checks-tight.json"
uv run python -m narracut.asr.context find work/toma "lo leí mal" "quita" --model "$DIR/settings.json"
uv run python -m narracut.review.preflight work/toma --model "$DIR/settings.json"
```

Se mezcla una copia mono a 16 kHz en memoria. Ante cancelación fuerte se usa el canal con más variación. Se eligen límites de baja energía en ventanas de hasta 23 s sin solapamiento. Una palabra puede quedar dividida si falta una pausa. Los índices de muestra se refieren al WAV de entrada. Un SRT del crudo deja de estar sincronizado después de editarlo. Genera la versión para vídeo con la pista de voz ya montada.

- transcript.txt conserva una línea por ventana. transcript.json incluye texto y tiempos en muestras.
- words.csv contiene segundos y muestras de las palabras alineadas. transcript.srt agrupa el texto en frases. Si falla la alineación se conserva el texto de la ventana completa en el SRT y se registra el problema en warnings.json.
- check_gaps.py busca actividad por encima de −38 dBFS durante al menos 240 ms en huecos de 420 ms o más. Vuelve a transcribir con contexto breve. Con --tight se reduce el contexto si persiste actividad sin alinear. El comando con --compare contrasta ambos modelos en review-gaps.csv. En checks.json y checks-tight.json se enlaza cada reintento con sus tiempos. La carpeta gaps-v1 depende de la huella de los pesos. Puede señalar respiraciones, risas o ruido, y puede pasar por alto habla baja. Comprueba el original antes de decidir.
- Los tiempos son orientativos. La transcripción puede inventar nombres, unir sílabas o resumir intentos. Ninguno de estos comandos aprueba la escucha ni altera cortes.

Para medir la fidelidad con el crudo conocido ejecuta `"$PY" -m narracut.asr.bench_es data/training/*bruto.wav "$MODELO" work/asr-lab/ensayo.json`. También admite el archivo de pesos de whisper-cli. La referencia en data/annotations/asr-es.json contiene nueve extractos difíciles anotados a oído. Se mide distancia de edición por palabra sin puntuación, mayúsculas ni diacríticos, y si aparece cada frase el número de veces esperado. Las cifras de esta muestra no estiman la precisión de toda la grabación. El contexto y la segmentación afectan al resultado.

## API opcional

Con autorización para enviar la narración a OpenAI mediante Classbook, listen.py usa SSH cloud, lee la clave solo en el VPS y llama a Responses con gpt-6.3-astra y store desactivado. Cada archivo se envía por separado sin historial. Estos comandos consumen saldo. La transcripción local es opcional y sirve para buscar nombres o comparar escenas.

```sh
uv run python -m narracut.review.listen /ruta/voz.wav work/listen --mode raw --blocks 0
uv run python -m narracut.review.listen /ruta/voz.wav work/listen --mode raw
uv run python -m narracut.audio.draft work/toma /ruta/al/report.json work/borrador
```

El primer comando prueba el bloque 0. La ejecución integral reutiliza la caché y crea report.json solo tras comprobar la cobertura. El programa subdivide entradas demasiado largas y guarda las respuestas válidas de forma atómica. Las denegaciones de facturación detienen el trabajo. Reanuda con los mismos parámetros al restablecer el servicio. No envíes otro lote al recibir billing_not_active.

El borrador combina indicios acústicos, pausas en ambos canales y las tomas que sugiere el modelo. Conserva zonas ambiguas. No toca review.json ni aprueba tomas. Para aprobar una sesión usa los controles de revisión de la skill y narracut.py. El render ordinario exige resolver las dudas. El archivo timeline.csv registra las muestras del crudo y del resultado.

## Edición supervisada con una referencia existente

Este modo requiere el mismo material ya editado en PCM16 de 48 kHz y una ganancia de referencia conocida. Está probado con Juego de la Selva y +12 dB. Recupera posiciones por huellas de la onda del canal izquierdo y comprueba discrepancias antes de renderizar ambos canales desde el crudo. No usarlo para evaluar una prueba a ciegas.

```sh
uv run python -m narracut.audio.conform /ruta/crudo.wav /ruta/limpio.wav work/base --gain-db 12
uv run python -m narracut.audio.revise work/base /ruta/corrections.json work/revision
uv run python -m narracut.audio.master work/revision/edit.wav work/revision/voice.wav
uv run python -m narracut.review.audit_voice work/revision
```

Las correcciones contienen parent_sha256 del montaje, map_sha256 del CSV y cuts en muestras del montaje anterior con motivos. Recalcula el mapa al corregir. La auditoría verifica huellas, orden, ausencia de reutilización de muestras, PCM interior, fundidos, continuidad y duración. Las métricas de voz se obtienen con FFmpeg ebur128. La auditoría técnica no acredita la escucha editorial.

Para una segunda escucha nueva usa listen.py con `--mode qa` en el montaje y en el máster. Si hay que corregir una versión, resume_qa.py compara cada ventana completa de la revisión anterior, incluido contexto, en los dos canales. Omite las ventanas que cambian o cruzan cortes. Sin --send genera la lista de pendientes localmente. Añadir --send envía solo lo pendiente cuando haya autorización y servicio.

```sh
uv run python -m narracut.review.resume_qa work/jungle-reference work/jungle-v2 work/listen edit.wav
uv run python -m narracut.review.resume_qa work/jungle-reference work/jungle-v2 work/listen voice.wav
```

La revisión de las zonas cercanas al segundo 30 del primer ensayo largo se puede reanudar con recheck.py y la ruta de su report.json. Ese comando también usa la API. Una coincidencia de muestras permite reutilizar el informe del modelo, pero sus dudas siguen pendientes de criterio editorial.

## AUP4

Trabaja sobre una copia con SHA-256 comprobado del proyecto cerrado. No uses una copia con base de datos abierta, WAL o cambios sin guardar. El extractor admite el formato guardado de Audacity 4.0.1 probado aquí, una pista estéreo enlazada a 48 kHz, múltiples clips y bloques flotantes sin efectos. Rechaza mezclas no compatibles, solapamientos, automatizaciones no unitarias, cambios de velocidad y recuperación pendiente. En esos casos usa la exportación de Audacity.

```sh
uv run python -m narracut.audio.audacity /ruta/copia.aup4 work/extraido
uv run python -m narracut init work/nueva work/extraido/input.wav
```

original.wav es RF64 flotante con recortes, posición de los clips y silencios. Conserva picos superiores a la escala digital convencional. input.wav es la copia PCM16 con ganancia uniforme para evitar saturación. project.json guarda las huellas, el factor aplicado y el mapa por canal. El extractor lee la versión guardada, sin concatenar el historial ni los identificadores físicos. La mezcla con varias pistas independientes y la comparación con una exportación de Audacity siguen pendientes.

## Control del consumo y entrega

Usa `--max-requests N` en listen.py, recheck.py o resume_qa.py para limitar los intentos remotos por ejecución, incluidos los reintentos. Las respuestas de caché no consumen el cupo. El límite cuenta solicitudes, no dólares. Si no se indica, se procesa el lote seleccionado. Para trabajar sin red usa packets.py.

Ejecuta `uv run python -m narracut.audio.session work/jungle-v2` tras la auditoría para crear voz.rpp y correcciones.txt. La primera pista reproduce el máster. La segunda, silenciada, referencia el crudo con las tomas individuales. Para editar las tomas, silencia la primera y activa la segunda. La pista del crudo mantiene la dinámica original. La sesión usa una ruta local absoluta al crudo. Las etiquetas de Audacity se refieren al WAV revisado.

## Ensayo de Juego de la Selva

La primera pasada de Astra abarcó 290 bloques del crudo. No se convirtieron sus avisos en aprobaciones. Los fragmentos antiguos de 45 s se conservan en caché para no pagar otra vez por la escucha. La revisión de ventanas del segundo 30 quedó en 224 de 289 antes del error de facturación. La transcripción local cubrió los 201 bloques del montaje de referencia. No acredita escucha nativa.

El borrador sin referencia de work/jungle-auto-v2 propone 127 descartes de toma y 1.955 reducciones de pausa. Se ajustaron las reglas tras comparar el primer ensayo con el limpio. Hace falta otra obra para validarlas de forma independiente.

La versión work/jungle-v2 se reconstruyó con ayuda de la referencia y luego se corrigieron diez pasajes. El limpio repetía casi tres minutos del mismo crudo con empalmes distintos. Se mantuvo la primera pasada, incluida la indicación de fin del recuerdo. El mapa corregido no reutiliza muestras. Las huellas, la revisión técnica, el estado de ambas escuchas y el registro de cambios están en esa carpeta. La sesión de REAPER solo se comprobó estructuralmente. La aceptación editorial sigue pendiente.

## Segunda revisión sin red

La edición asistida acepta correcciones `[inicio, fin, motivo]` en muestras del montaje padre. Para rescatar una toma añade `[desde, hasta]` como cuarto campo con muestras del crudo original. Una inserción usa inicio igual a fin. La herramienta exige orden cronológico, evita reutilizar muestras y calcula el desplazamiento neto para informes y marcas posteriores.

Primero genera ambos manifiestos con `narracut.review.resume_qa` sin `--send`. La caché de API puede estar vacía. Para cada revisión usa como padre la versión inmediatamente anterior. En Apple Silicon, prepara Gemma una vez en un entorno independiente.

```sh
uv venv work/qa3/env --python 3.12
uv pip install --python work/qa3/env/bin/python mlx-vlm==0.8.5 soundfile scipy
work/qa3/env/bin/hf download mlx-community/gemma-4-e2b-it-4bit --revision 238767527555cb75a05732a84dff5d6ba0dd6809 --local-dir work/models/gemma-4-e2b-it-4bit
```

Tras instalar el modelo, usa estos comandos desde la raíz del proyecto.

```sh
for stage in edit voice; do
  uv run python -m narracut.review.resume_qa work/padre work/revision work/listen "${stage}.wav"
done
work/qa3/env/bin/python -m narracut.review.local_qa work/revision work/models/gemma-4-e2b-it-4bit
```

Los informes `*-qa.json` conservan la revisión anterior compatible. Los archivos `*-local.json` registran el resto. Al cambiar una versión solo se reutiliza una ventana anterior cuando coinciden las muestras de ambos canales, incluido el contexto. El modelo recibe audio mono de 16 kHz. Un núcleo dura como máximo 23 segundos y lleva hasta dos segundos extra a cada lado.

Un comentario del modelo puede repetir el diálogo normal, omitir una vacilación o confundir un nombre. Comprueba los avisos en el original, vuelve a escuchar los cortes y anota qué decisiones quedan abiertas. El campo de estado de cada revisión refleja el momento del render. La cobertura final se calcula aparte y no modifica la revisión manual de la sesión del crudo.

## Entrega portátil

Transcribe el máster definitivo con el comando literal de arriba sin `--job`. Usa la carpeta de configuración impresa por esa ejecución. El empaquetador necesita el historial de revisiones asistidas, la auditoría y ambas revisiones de audio.

```sh
uv run python -m narracut.audio.delivery work/revision work/revision/literal/ID/transcript.json "deliveries/Obra" --proxy
(cd "deliveries/Obra" && shasum -a 256 -c "04 Control/SHA256SUMS")
```

El destino debe ser nuevo. Cada entrega incluye el crudo en una copia independiente, el montaje sin nivelar, el máster, tiempos y controles. REAPER enlaza sus medios con rutas relativas. Los marcadores y las etiquetas de Audacity reflejan las correcciones acumuladas en el tiempo de salida. La segunda pista de REAPER usa el crudo con sus fundidos y queda silenciada al abrir el proyecto. Si se retoca, hay que volver a masterizar y a sincronizar los tiempos.

La opción `--proxy` añade un MP3 mono de 64 kb/s para escuchar en otro dispositivo. Para editar usa el WAV a 48 kHz. En la quinta versión de Jungle Juice, la exportación completa del máster desde REAPER 7.86 coincidió muestra por muestra con el WAV. Al exportar la pista de tomas en solitario, el interior de cada elemento coincidió con el montaje y las diferencias quedaron limitadas a sus fundidos de 3 ms.

## Montaje desde el crudo y evaluación separada

El editor independiente trabaja con WAV PCM16 a 48 kHz. Lee la voz en los dos canales cada 5 ms. Primero transcribe cada intervención de forma independiente en español. Una pausa de 180 ms por debajo de −36 dBFS delimita las intervenciones. Esto ayuda a reconocer intentos que se pierden al transcribir fragmentos largos. El ruido, las respiraciones y las sílabas suaves requieren escucha adicional.

Usa los entornos locales de Cohere y Gemma descritos arriba. Empieza con una carpeta nueva por versión y conserva los resultados de la primera lectura.

```sh
FUENTE=/ruta/crudo.wav
D=work/independiente
J="$D/v1"
ASR=work/asr-lab/env/bin/python
MODELO=work/models/cohere-transcribe-2.0-nano-8bit
"$ASR" -m narracut.asr.utterances "$FUENTE" "$MODELO" "$D/frases"
uv run python -m narracut.audio.raw_edit "$FUENTE" "$D/frases/utterances.json" "$J"
uv run python -m narracut.audio.master "$J/edit.wav" "$J/voice.wav"
uv run python -m narracut.review.audit_voice "$J"
"$ASR" -m narracut.asr.literal "$J/voice.wav" "$MODELO" "$J/literal"
work/qa3/env/bin/python -m narracut.review.local_qa "$J" work/models/gemma-4-e2b-it-4bit --master-only
```

La primera selección automática es conservadora. Escucha cada propuesta dudosa y compara el contexto anterior y posterior. Inspecciona las repeticiones sobre la transcripción del máster. Usa el directorio de salida que imprime literal. Las coincidencias incluyen diálogos, chistes, nombres y énfasis deliberados. El informe no cambia el audio.

```sh
T="$J/literal/ID"
uv run python -m narracut.review.restarts "$T/words.csv" "$J/revisar.csv"
```

Para corregir, ejecuta raw_edit con una carpeta nueva y `--decisions decisiones.json`. El campo `utterances_sha256` vincula el documento a los bytes exactos de utterances.json. En `overrides` cada clave es el índice de la intervención desde cero. Un valor cero elimina la intervención, un entero positivo conserva ese número de palabras iniciales y null conserva la intervención completa. El modo `adjust` modifica las propuestas automáticas. El modo `explicit` parte de todas las intervenciones y aplica solo las decisiones enumeradas. `edges` admite pares de inicio y fin absolutos en muestras del crudo con null para dejar ese extremo automático. `internal` admite pares de descarte dentro de un tramo conservado. Todos los fines son exclusivos. Cada versión guarda los intervalos y las huellas en plan.json.

Al volver a masterizar puedes añadir `--previous-raw work/independiente/v1` a local_qa con `--master-only`. Para actualizar el texto usa `narracut.asr.refresh ANTERIOR NUEVO TRANSCRIPT_ANTERIOR MODELO DIRECTORIO_NUEVO` en el entorno ASR. Ambos comprueban las muestras de los dos canales antes de reutilizar una ventana. Se vuelve a procesar cada intervalo modificado. Si falla la alineación, literal subdivide la ventana y mantiene un aviso si persiste el problema.

Cuando exista una edición humana, termina y congela el montaje antes de comparar. El proceso de evaluación recibe la carpeta de referencia alineada con conform y devuelve solo resultados agregados. Nunca alimentes el selector con esa referencia, su mapa ni sus correcciones.

```sh
uv run python -m narracut.analysis.compare_edit "$J" work/referencia > "$J/comparison.json"
uv run python -m narracut.audio.delivery "$J" "$T/transcript.json" "deliveries/Obra - desde crudo" --raw-only --proxy
```

La comparación cuenta una sola vez cada intervalo de 5 ms del crudo, incluso si la referencia lo repite. Calcula la actividad común sobre la referencia y sobre el montaje por separado a −35 y −25 dBFS. No mide transcripción, orden, naturalidad ni corrección semántica. La exportación comprueba el máster, la línea de tiempo, los archivos de REAPER y la cobertura automatizada. La aprobación editorial sigue siendo independiente.
