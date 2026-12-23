# Aprender a editar narración en español

El modelo propone qué tomas o finales de frase descartar. El montaje recorta el WAV original y genera un mapa en muestras. Las propuestas necesitan escucha editorial, sobre todo en nombres, bromas, énfasis, instrucciones al editor y cambios de personaje. El sistema no sintetiza voz ni reordena tomas.

## Primera pasada en este Mac

Desde la raíz usa un WAV PCM16 de 48 kHz y una carpeta nueva por experimento. El entorno de Apple Silicon se instala con las instrucciones de [transcripción local](AUDIO.md#transcripción-literal-en-español-sin-api). Basta la variante Nano de 8 bits. El ensayo usó MLX 0.32.5 y MLX Audio 0.6.12. Hace falta el directorio privado completo de pesos entrenados o entrenar uno nuevo.

```sh
PY=work/asr-lab/env/bin/python
WAV=/ruta/crudo.wav
R=work/learning/nueva
"$PY" -m narracut.learning "$WAV" "$R"
```

Este comando procesa el audio localmente. Guarda la transcripción literal en `speech/`, los vectores en `features/`, seis propuestas y sus huellas en `predictions/`. Por defecto solo propone. Para escuchar un montaje inicial, añade al primer comando `--render multimodal-draft`, `--render multimodal-strict` o `--render consensus`. El resultado queda en `draft/edit.wav`, junto a `timeline.csv` y `plan.json`. Si ya calculaste las propuestas, puedes montar otra sin repetir el análisis.

```sh
"$PY" -m narracut.audio.raw_edit "$WAV" "$R/speech/utterances.json" "$R/conservador" \
  --decisions "$R/predictions/consensus.json"
```

## En Windows o cualquier equipo sin Apple Silicon

El mismo flujo corre con PyTorch. En Windows conviene una tarjeta NVIDIA: la cadena usa CUDA si la encuentra, y si no, la CPU, que es varias veces más lenta.

Usa los mismos pesos de 8 bits que el Mac:
- **Codificador:** `narracut/asr/cohere_torch.py` descuantiza el checkpoint de mlx-community dentro del modelo CohereAsrV2 de `transformers`.
- **Editor:** se ejecuta en numpy, también en el Mac.
- **Alineación de palabras:** es la de mlx-audio, copiada en `narracut/asr/cohere_align.py`.

Así, los proyectos procesados en uno y otro equipo alimentan los mismos modelos entrenados. Medido contra mlx en un extracto real de 6 min:
- **Estados del codificador:** coseno ≥ 0,999.
- **Tiempos de palabra:** a 10 ms o menos.
- **Cortes:** los mismos 23 estrictos y 50 borradores del modelo principal.
- **Texto:** coincide salvo en algún nombre dudoso, donde los dos motores empatan dentro del redondeo de bfloat16.

La misma prueba se repitió en Windows 10, en una RTX 3070 con CUDA 12.8 y torch 2.11, el 2026-12-19. Se compara con el Mac:
- **Velocidad:** 6 min de audio en 64 s, contando la carga de los modelos.
- **Texto:** 128 de 134 intervenciones idénticas y un acuerdo del 99,4 % por palabra.
- **Reglas:** los mismos 7 cortes.
- **Cortes estrictos:** los mismos 23 en multimodal y 25 de 26 en tiempo+texto.
- **Consenso:** los 10 cortes del Mac más uno.

```sh
uv sync --locked --extra model                              # torch con CUDA 12.8 en Windows; mlx en Apple Silicon
uv run python -m narracut.learning.setup fetch              # los dos codificadores públicos, con su huella
uv run python -m narracut.learning.setup unpack pesos.zip   # los modelos entrenados
uv run python -m narracut.learning.setup check
```

Los modelos entrenados son privados y nunca entran en el repositorio. En un equipo que los tenga, `setup pack pesos.zip` los empaqueta junto con sus huellas, y el paquete viaja a mano. Después, los comandos de [Audio nuevo de varias horas](#audio-nuevo-de-varias-horas) funcionan igual, con `uv run python` en lugar de `$PY`. `NARRACUT_ASR_BACKEND=torch` o `=mlx` fuerza el motor.

### Desarrollo y entrenamiento desde PowerShell

En Windows x64 usa la raíz del clon. Para desarrollar Sona y entrenar en el mismo entorno, instala ambos extras. Si hace falta FFmpeg, el siguiente bloque deja una copia del ejecutable incluido en Studio dentro del entorno. Repite el bloque si recreas `.venv`.

```powershell
uv sync --locked --extra model --extra studio
if (!(Get-Command ffmpeg -ErrorAction SilentlyContinue) -and !(Test-Path .venv/Scripts/ffmpeg.exe)) {
    $exe = uv run --no-sync python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
    Copy-Item $exe .venv/Scripts/ffmpeg.exe
}
uv run --no-sync python -m narracut.learning.setup check
npm.cmd --prefix studio-ui ci
npm.cmd --prefix studio-ui run build
uv run --no-sync python -m unittest
```

Con los dos codificadores y los pesos h2 instalados, este flujo procesa un WAV PCM16 a 48 kHz sin conexión a ChatGPT. Usa un identificador de sesión propio y una carpeta de salida nueva. `cascade-local` conserva las decisiones del modelo local y deja cada caso dudoso en la cola de Sona. `cascade` también pide escuchas externas y necesita una sesión configurada.

```powershell
$L = 'work/learning'
$D = "$L/labels-05"
$Out = "$L/mi-obra"
uv run --no-sync python -m narracut.learning C:/Audio/crudo.wav $Out --session mi-obra-01 --model $D/model-01h2 --verifier $D/model-02h2 --boundary-model $D/model-03h2 --blend-threshold 0.65 --render cascade-local
if ($LASTEXITCODE -eq 0) {
    uv run --no-sync python -m narracut.studio.prepare $Out --breaths $L/labels-06/respiraciones.json
}
```

El entrenamiento usa PyTorch con CUDA o CPU en Windows y MLX en Apple Silicon. Los dos producen archivos safetensors compatibles con la inferencia en NumPy. Cada entrenamiento puede dar pesos y métricas distintos. Para reproducir las tres etapas con Ejecutor, conserva las carpetas privadas de características, pares y prosodia, las etiquetas v2 y los archivos originales `raw.json`, `plan.json` y `timeline.csv` de la sesión. Mantén sus bytes intactos para validar las huellas. El paquete de pesos por sí solo sirve para inferencia.

```powershell
$L = 'work/learning'
$E = "$L/ejecutor"
$R = 'work/independent/ejecutor/release'
$H = "$L/labels-05/ejecutor-human-v2.npy"
$D = "$L/candidato-$(Get-Date -Format yyyyMMdd-HHmmss)"
uv run --no-sync python -m narracut.learning.train $E $R $D/model-01 --human $H
uv run --no-sync python -m narracut.learning.verifier fit $E $L/verifier-02/ejecutor $R $D/model-02 --human $H
uv run --no-sync python -m narracut.learning.boundaries fit $E $L/verifier-02/ejecutor $L/verifier-03/ejecutor $R $D/model-03 --human $H
```

Evalúa los tres candidatos en otra sesión antes de sustituir h2. Para probarlos usa las tres rutas de salida en `--model`, `--verifier` y `--boundary-model`.

## Cómo se revisa y aprende

1. Escucha el crudo con las tomas anteriores y posteriores. En `review.csv` están todas las intervenciones, sin mostrar el veredicto del modelo. La prioridad combina desacuerdo, incertidumbre y una muestra aleatoria del 5 % para auditar puntos ciegos. En `predictions/review.csv` hay una lista más corta con las propuestas y sus motivos. Las dos usan segundos del original e índices `unit` desde cero.
2. Edita solo `decision` y `note` del primer CSV. Usa `keep` para conservar, `drop` para descartar o un entero positivo para conservar las primeras N palabras y quitar el resto. Comprueba el orden de `words` en `speech/utterances.json`. Deja en blanco cualquier caso pendiente o que requiera empalmes internos. Conserva una copia por versión.
3. Exporta las decisiones explícitas. Se comprueban huellas del audio y la transcripción, tiempos, número de palabras e índices duplicados. Al montar este JSON, las filas vacías conservan el habla y el ensamblador sigue ajustando los silencios. El entrenamiento ignora las filas vacías.

```sh
"$PY" -m narracut.learning.feedback "$R/features" "$R/speech/utterances.json" \
  "$R/predictions" "$R/review.csv" --collect "$R/revisado.json"
"$PY" -m narracut.audio.raw_edit "$WAV" "$R/speech/utterances.json" "$R/revisado" \
  --decisions "$R/revisado.json"
```

4. Verifica uniones, sílabas débiles, tomas descartadas y continuidad. Revisa el montaje completo antes del máster y sigue [la guía de entrega](AUDIO.md). Ninguna predicción acredita una escucha.
5. Para entrenar otra versión usa una sesión larga con plan de edición desde el crudo y añade grabaciones distintas ya corregidas. Repite `--feedback` por grabación. Reserva obras, sesiones y narradores completos para evaluar. Mantén extractos, conversiones y duplicados de una misma sesión en la misma partición. La comprobación SHA-256 solo bloquea archivos idénticos.

```sh
D=work/learning
"$PY" -m narracut.learning.train "$D/ejecutor" work/independent/ejecutor/release \
  "$D/model-02" --feedback "$R/features" "$R/revisado.json"
"$PY" -m narracut.learning /ruta/otra-sesion.wav "$D/prueba-02" --model "$D/model-02"
```

Para reconstruir las características de entrenamiento desde otra sesión, usa la misma transcripción por pausas con la que se creó el plan. Al omitir `--feedback` se entrena solo con el plan base. Los nombres de carpeta de salida deben estar libres.

```sh
ENC=work/models/cohere-transcribe-2.0-nano-8bit
ASR=work/independent/ejecutor/short/utterances.json
"$PY" -m narracut.learning.encode work/ejecutor/input.wav "$ASR" "$ENC" "$D/ejecutor-nuevo"
"$PY" -m narracut.learning.features "$ASR" "$D/ejecutor-nuevo"
"$PY" -m narracut.learning.train "$D/ejecutor-nuevo" work/independent/ejecutor/release "$D/replica"
```

6. Fija el modelo y las predicciones antes de abrir la referencia. Con una referencia alineada que tenga `conform.json` y `timeline.csv`, ejecuta el evaluador aparte. El informe solo contiene agregados. Para comparar versiones en un conjunto de desarrollo usa la misma selección de obras y mide también los errores por hora y por categoría. Guarda una prueba final inédita.

```sh
T="$D/prueba-02"
"$PY" -m narracut.learning.evaluate "$T/features" "$T/speech/utterances.json" \
  "$T/predictions" /ruta/referencia-alineada "$T/metricas.json"
```

## Arquitectura y coste

- El reconocedor [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) produce texto literal en español y marcas por palabra. Una segunda lectura toma las capas 8 y 18 de su codificador [Conformer](https://arxiv.org/abs/2005.08100), con pesos fijos. Usa bloques de 24 s con 3 s adicionales a cada lado cuando están disponibles y promedia dos vectores de 768 componentes por palabra.
- Se añaden 31 características de duración, pausas, posición, puntuación, coincidencias de palabras y semejanza acústica entre intentos cercanos. La variante de texto y tiempos excluye los vectores acústicos y las medidas derivadas de ellos. Ninguna variante recibe un limpio.
- Cada clasificador multimodal aprende 62.225 parámetros. Proyecta el audio a 16 dimensiones y procesa el contexto anterior y posterior mediante cinco convoluciones temporales residuales con dilataciones 1, 2, 4, 8 y 16. Se entrenan tres inicializaciones por variante con AdamW, abandono aleatorio y parada temprana. Se promedian los logits y se aplica [calibración por temperatura](https://arxiv.org/abs/1706.04599).
- El borrador usa umbral 0,5. El modo estricto original buscaba al menos 50 aciertos y 99,5 % de precisión empírica en calibración. Si no lo logra se abstiene. El consenso exige que las dos variantes estrictas elijan el mismo límite y existan palabras alineadas. Solo se eliminan finales contiguos o intervenciones completas. Los límites finos y los fundidos los aplica el motor de audio.
- Los seis clasificadores y sus estadísticas ocupan alrededor de 1,2 MB, además del codificador de 539 MiB. En este Mac M4, repetir la predicción de Jungle Juice con la transcripción y vectores ya disponibles tomó 0,96 s en una ejecución. El procesamiento inicial del WAV tiene un coste adicional.

## Ensayo 01

El modelo aprendió del plan de Ejecutor realizado desde el crudo con revisión asistida. Es supervisión débil, pendiente de validación humana. De 35.240 unidades, 24.385 se destinaron a entrenamiento, 5.060 a selección de época y 5.283 a calibración. Se excluyeron dos bandas de 256 unidades para separar los tramos temporales. Las tres particiones pertenecen a la misma grabación.

Jungle Juice quedó fuera del entrenamiento y la calibración. La obra era conocida por trabajos previos. Se comparó una sola grabación con la referencia alineada después de fijar las decisiones. El ensayo compara primeras pasadas automáticas. Las entregas con revisión asistida se conservan por separado.

| Método | Precisión del descarte | Descartes detectados | Cortes que tocan contenido conservado |
| --- | ---: | ---: | ---: |
| Reglas | 96,50 % | 11,69 % | 17 de 224 |
| Texto y tiempos | 94,44 % | 80,76 % | 144 de 1.360 |
| Texto y tiempos, estricto | 98,16 % | 50,64 % | 26 de 845 |
| Audio, texto y tiempos | 97,08 % | 87,51 % | 74 de 1.409 |
| Audio, texto y tiempos, estricto | 98,22 % | 48,63 % | 24 de 782 |
| Consenso | 99,51 % | 24,31 % | 4 de 375 |

Se mide la mitad central de cada palabra temporizada o, si falta alineación, del intervalo de voz completo. Se excluyeron 143 de 35.970 unidades por límites mixtos o duración nula. Se unifican los tramos duplicados de la referencia. La precisión divide aciertos entre descartes evaluables propuestos. La detección divide aciertos entre 5.894 descartes de referencia. Cada intervención con un descarte cuenta como un corte, aunque afecte a varias palabras. Estas cifras no miden si una unión suena natural ni si la narración tiene sentido.

El borrador multimodal acertó 5.158 descartes y quitó 155 unidades conservadas. Otros 75 cortes tocaron zonas inciertas, con posible solapamiento entre categorías. La precisión estricta bajó de 99,73 % en calibración a 98,22 % en Jungle Juice. En consenso aún hubo siete unidades conservadas afectadas y ocho cortes que tocaron zonas inciertas. La lista breve incluyó 1.673 de 3.919 intervenciones, 56 min 11 s sin contexto. Fuera quedaron 198 unidades descartables distribuidas en 84 intervenciones.

## Qué validar antes de automatizar más

- Recoger decisiones humanas tanto de intentos fallidos como de repeticiones intencionadas, instrucciones de montaje, nombres, pausas y muletillas. Conservar ejemplos de cada sesión al reentrenar y auditar una muestra aleatoria.
- En las discrepancias, comparar una segunda escucha acústica con contexto más largo y una transcripción independiente. Evaluar por separado omisiones, cambios de significado, sílabas truncadas, repeticiones residuales y uniones audibles por hora. Usar el original para resolverlas.
- Contrastar en varias obras y narradores independientes. Medir incertidumbre por sesión y dar prioridad a evitar pérdidas de palabras útiles. Un umbral aprendido en una sesión puede fallar en otra. Mientras haya pérdidas sin resolver, mantener la aprobación editorial y la segunda escucha integral.

## Investigación que orientó el diseño

[Wagner, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/wagner26_interspeech.html) estudia transcripción literal y tiempos. [Kordt y colaboradores, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/kordt26_interspeech.html) analizan vacilaciones y olvido al adaptar modelos con pocos datos. [Husain y colaboradores, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/husain26_interspeech.html) muestran por qué conviene medir nombres y pausas por separado. El trabajo sobre [fusión acústica y textual](https://arxiv.org/abs/2211.14700) motivó comparar ambas variantes. [Mind the Pause, ACL 2026](https://aclanthology.org/2026.acl-long.2137/) estudia corrección de texto multilingüe con etiquetas de disfluencia. Estos trabajos respaldan enfoques que conviene probar. El rendimiento en montaje de narración española se debe medir con grabaciones propias.

## Segundo verificador de tomas

El verificador revisa todas las intervenciones, incluidas las que el primer modelo conservó. Para usarlo en un Mac con Apple Silicon instala los dos modelos de [transcripción local](AUDIO.md#transcripción-literal-en-español-sin-api), las dependencias opcionales y los pesos privados de ambos clasificadores. LightGBM utiliza libomp en macOS. En esta máquina ya está instalado.

```sh
PY=work/asr-lab/env/bin/python
uv pip install --python "$PY" rapidfuzz==4.0.0 lightgbm==4.7.0
"$PY" -m narracut.learning /ruta/crudo.wav work/learning/otra --verify
```

Usa una carpeta nueva. El comando guarda las decisiones iniciales en `predictions/`, una segunda lectura literal en ventanas de 23 s en `literal/`, las características del segundo modelo en `second/` y las propuestas comparadas en `verified/`. Todo el análisis del audio es local.

- Revisa `verified/review.csv` junto al original. Los números en las columnas de cada método son palabras a conservar. Cero propone suprimir toda la intervención. Una celda vacía la conserva. Cada triple de `internal_repeats` indica el índice del primer intento, el del reinicio y el número de palabras coincidentes, desde cero.
- Comprueba `omissions.csv` y `alignment_alerts`. Se incluyen intervalos de al menos 340 ms sin palabras alineadas y palabras cortas de al menos 850 ms. En estas zonas pueden esconderse falsos comienzos, tos, risas y respiraciones. Escucha también las tomas vecinas y las repeticiones que el transcriptor puede haber resumido.
- La lista reúne los avisos de las dos pasadas. Registra decisiones editoriales en el `review.csv` de la raíz del experimento. Para conservar parte de una intervención con un error interior, verifica en la onda y usa `edges` o `internal` en una copia de las decisiones explícitas de raw_edit. Estos ajustes finos se reservan para el montaje y no entran en el entrenador de correcciones por palabra.
- Para un borrador añade `--render agreement`. Solo acepta límites coincidentes. También se pueden comparar `verifier`, `combined` y `protected`. El último exige una repetición literal suficientemente larga en una toma posterior que permanezca en la salida. Ningún modo aprueba la entrega.

### Entrenamiento reproducible

Se reutilizan las marcas temporales de Nano. El segundo codificador Cohere Transcribe 2 de 8 bits extrae representaciones de las capas 8 y 24 directamente del crudo. Usa los mismos tiempos y otra segmentación de Nano para contrastar el texto. Ambos sistemas pueden compartir errores de transcripción.

Cada posible final de frase se compara con hasta diez intentos posteriores dentro de 30 s y 64 unidades. Se combinan similitud acústica, coincidencias de prefijos, distancia de edición, pausas y diferencias entre lecturas. Tres clasificadores LightGBM aprenden con 257 características. Tres redes convolucionales temporales aprenden con dos vectores acústicos de 1.280 componentes y 31 variables de contexto. Se promedian los logits de ambas familias y se calibra la temperatura solo en la partición reservada para ello.

El segundo entrenamiento usa el mismo plan desde crudo de Ejecutor y las mismas particiones temporales del ensayo 01. No se entrena con salidas de la primera red. Los comandos siguientes crean una réplica sin sobrescribir los pesos existentes.

```sh
PY=work/asr-lab/env/bin/python
D=work/learning/verifier-02
E=work/independent/ejecutor
"$PY" -m narracut.learning.encode work/ejecutor/input.wav "$E/short/utterances.json" \
  work/models/cohere-transcribe-2.0-8bit "$D/nuevo" --second-pass
"$PY" -m narracut.learning.retakes work/learning/ejecutor "$E/short/utterances.json" \
  "$E"/literal/*/transcript.json "$D/nuevo"
"$PY" -m narracut.learning.verifier fit work/learning/ejecutor "$D/nuevo" "$E/release" "$D/replica"
```

Para otra obra con referencia alineada, ejecuta primero la predicción sin abrir el limpio. Usa `verified` al evaluar la segunda pasada. No reutilices obras de prueba ni extractos para entrenar o elegir umbrales.

```sh
T=work/learning/otra
"$PY" -m narracut.learning.evaluate "$T/features" "$T/speech/utterances.json" \
  "$T/verified" /ruta/referencia-alineada "$T/metricas-02.json"
```

### Resultados de la segunda pasada

La detección y precisión se miden sobre unidades de la transcripción según el ensayo 01. Jungle Juice ya se había evaluado en ese ensayo. La repetición sirve para detectar cambios, con generalización pendiente en otras sesiones.

| Método | Detección | Precisión | Cortes en conflicto con la referencia | Cortes con unidades ambiguas |
| --- | ---: | ---: | ---: | ---: |
| Primera red | 87,51 % | 97,08 % | 74 de 1.409 | 75 |
| Segundo verificador | 89,51 % | 96,33 % | 86 de 1.439 | 80 |
| Promedio de logits | 89,28 % | 96,78 % | 75 de 1.427 | 80 |
| Acuerdo de límites | 81,96 % | 97,81 % | 51 de 1.272 | 71 |
| Con reemplazo literal | 6,04 % | 98,34 % | 2 de 100 | 3 |

La lista ampliada señala 1.739 de 3.919 intervenciones. Dentro de ellas hay 5.715 de las 5.894 unidades descartables de referencia. Quedan 179 distribuidas en 74 intervenciones. La lista se amplió después de observar errores en esta obra, por lo que la cobertura es exploratoria. Se verificó que la ampliación conservó todas las decisiones automáticas originales.

La entrega de revisión 02 parte de la edición anterior desde el crudo. Incluye correcciones escuchadas y ajustadas en el WAV fuente, con 32 intervenciones modificadas mediante decisiones o límites y cinco nuevos cortes interiores. La comparación de actividad se hizo después de fijar el montaje. La inspección automática del máster incluye ventanas cuyo audio estéreo se comprobó idéntico al de una inspección anterior. Las observaciones de voz del modelo local pueden repetir el propio prompt o citar una frase válida. Requieren comprobación auditiva.

## Verificador 03 y límites de cada toma

Para una grabación nueva usa los dos codificadores y los modelos privados 01, 02 y 03. El comando conserva la primera y la segunda pasada, genera medidas acústicas en `prosody/` y guarda las propuestas sin renderizar en `proposals/`. Los flujos anteriores siguen disponibles.

```sh
PY=work/asr-lab/env/bin/python
"$PY" -m narracut.learning /ruta/crudo.wav work/learning/nueva-03 --boundaries
```

1. En `proposals/review.csv`, empieza por discrepancias y por las filas de `interior.csv`. Las columnas de cada método indican cuántas palabras conservar. Una celda vacía conserva toda la intervención. `new_alert` indica que la lista 02 omitió esa intervención. `boundary_peak` estima el máximo riesgo por unidad, sin indicar que haya que eliminar la intervención completa.
2. Escucha el crudo y las tomas adyacentes. Para ver una toma de reemplazo puede hacer falta avanzar hasta 15 segundos. Comprueba el significado, el énfasis y los nombres. En `interior.csv` se agrupan repeticiones internas, huecos, palabras estiradas y cambios de puntuación de al menos 0,5 a menos de 0,1 entre palabras adyacentes de la misma intervención. Son avisos para escuchar. No generan cortes interiores.
3. Registra decisiones explícitas en el CSV de la raíz del experimento siguiendo la sección de correcciones. Las revisiones asistidas y los casos de prueba no deben convertirse en etiquetas de entrenamiento. Para escuchar un borrador añade `--render boundary-blend` al comando inicial. Los otros modos de la tabla se eligen de igual manera. Incluso un borrador sin descartes ajusta las pausas.

### Medición en Jungle Juice

Se entrenó con el plan asistido de Ejecutor, pendiente de revisión humana. Jungle Juice quedó fuera del ajuste de pesos y de la calibración. Ya se conocía la obra. Las reglas de protección y el filtro de revisión interior se exploraron tras observar resultados agregados. Para estimar la generalización hace falta una sesión inédita con referencia independiente.

| Método | Precisión del descarte | Detección | Unidades conservadas afectadas | Cortes en conflicto | Cortes con ambigüedad |
| --- | ---: | ---: | ---: | ---: | ---: |
| verifier de 02 | 96,33 % | 89,51 % | 201 | 86 de 1.439 | 80 |
| combined de 02 | 96,78 % | 89,28 % | 175 | 75 de 1.427 | 80 |
| consensus de 01 | 99,51 % | 24,31 % | 7 | 4 de 375 | 8 |
| boundary-draft | 95,27 % | 88,21 % | 258 | 114 de 1.438 | 79 |
| boundary-strict | 97,13 % | 69,97 % | 122 | 50 de 1.003 | 53 |
| boundary-blend | 96,61 % | 89,87 % | 186 | 80 de 1.435 | 78 |
| boundary-cautious | 96,84 % | 84,88 % | 163 | 67 de 1.330 | 71 |
| boundary-agreement | 98,60 % | 58,36 % | 49 | 24 de 778 | 42 |
| boundary-precise | 99,48 % | 32,30 % | 10 | 6 de 445 | 16 |
| boundary-backed | 99,75 % | 13,34 % | 2 | 2 de 197 | 7 |

La precisión divide descartes acertados entre descartes evaluables. La detección usa los 5.894 descartes de la referencia. Se excluyeron 143 unidades ambiguas de las 35.970. Un mismo corte puede afectar unidades conservadas y ambiguas. La evaluación de 02 se reprodujo sin cambios. La coincidencia de actividad del máster asistido se mide aparte.

- Para buscar errores usaría `boundary-blend`. Promedia los logits de las tres pasadas acústicas y aplica 0,5. Logra el mayor F1 observado, 93,12 %. Frente a `verifier` recupera 21 descartes y evita 15 pérdidas netas. Frente a `combined` recupera 35 descartes a costa de 11 pérdidas adicionales. La versión `cautious` sube el umbral a 0,75.
- Para revisar primero propuestas conservadoras usaría `boundary-precise`. Exige el mismo límite en las cuatro lecturas de palabra, umbral estricto en la tercera, confianza alta en el descarte, inicio estable y ausencia de alertas internas. `boundary-backed` exige además un prefijo en una toma posterior que siga en el montaje. Permite variar la última palabra si la primera toma acaba truncada. Los modelos comparten transcripción y pueden equivocarse juntos.
- La lista ampliada pasa de 1.739 a 2.064 intervenciones y de 59 min 21 s a 68 min 01 s sin contexto. Deja fuera 86 unidades en 30 intervenciones, frente a 179 en 74. Al ampliar la lista anterior al mismo número de intervenciones por puntuación máxima de `combined`, quedan fuera 86 en 32 y se requieren 69 min 28 s. Buena parte de la mejora de cobertura procede de escuchar más audio.
- Hay 139 descartes anteriores a contenido conservado en 66 intervenciones. Incluso con predicciones perfectas, recortar solo finales limita la detección al 97,64 % si se protege todo lo conservado. La cola interior de 144 avisos identifica 19 de esas 66 intervenciones y 46 de las 139 unidades. Hay que revisar también fuera de la cola. El siguiente conjunto de entrenamiento necesita intervalos interiores anotados en muestras y contraejemplos de énfasis, nombres, instrucciones, tos y risas.
- La variación se estimó con 2.000 remuestreos pareados de 44 bloques de cinco minutos, asignando cada intervención a su primera palabra. El intervalo percentil del 95 % de la diferencia de `boundary-blend` frente a `verifier` fue de +0,008 a +0,603 puntos de precisión y de −0,018 a +0,816 de detección. Estos intervalos describen una grabación y no corrigen la selección entre variantes.

### Entrenamiento y control

La extracción analiza el canal de mayor energía en cada ventana de 10 ms. Usa nivel, periodicidad, frecuencia fundamental aproximada y proporción de energía de alta frecuencia. Resume cada palabra, intervención, últimos 180 ms, última palabra y entorno del inicio. Las 40 medidas nuevas se combinan con los datos de la segunda pasada y el contexto de las tomas vecinas hasta llegar a 440 columnas.

Tres modelos LightGBM estiman el descarte por unidad y otros tres el inicio del descarte. Para estos últimos se excluyen intervenciones ambiguas y las que exigen cortes internos. Los posibles comienzos compiten con la opción de conservar la frase. El desarrollo eligió 90 % de peso para el primer grupo y 10 % para el segundo. Se usaron 24.375 unidades para entrenar, 5.043 para desarrollo y 5.280 para calibración, con intervenciones completas y bandas de separación. El umbral estricto de 0,97 llegó al 99,61 % en calibración y bajó al 97,13 % en la otra obra.

En el control se reentrenaron los seis clasificadores con las 40 columnas del WAV a cero, manteniendo las representaciones acústicas anteriores. En `boundary-blend`, con las medidas activas hubo 5.297 aciertos y 186 pérdidas frente a 5.277 y 189 en el control. El beneficio observado es pequeño y depende del modo.

Para reproducir con las características ya preparadas, elige una carpeta nueva. El evaluador se ejecuta después de fijar las predicciones.

```sh
PY=work/asr-lab/env/bin/python
D=work/learning
V=$D/verifier-02
R=$D/replica-03
E=work/independent/ejecutor
A=work/independent/jungle/short/utterances.json
"$PY" -m narracut.learning.prosody work/ejecutor/input.wav "$E/short/utterances.json" "$D/ejecutor" "$R/ejecutor"
"$PY" -m narracut.learning.boundaries fit "$D/ejecutor" "$V/ejecutor" "$R/ejecutor" "$E/release" "$R/model"
"$PY" -m narracut.learning.prosody data/training/*bruto.wav "$A" "$D/jungle" "$R/jungle"
"$PY" -m narracut.learning.boundaries predict "$D/jungle" "$V/jungle" "$R/jungle" "$A" "$V/verified" "$R/model" "$R/proposals"
"$PY" -m narracut.learning.evaluate "$D/jungle" "$A" "$R/proposals" work/jungle-reference "$R/report.json"
```

## Empalmes interiores y evaluación 04

El ensayo 04 añade un clasificador de reinicios, dos filtros experimentales y una lectura separada de los huecos activos. Usa los pesos privados instalados de las tres pasadas anteriores. Para una grabación nueva, usa una carpeta vacía y el mismo identificador para todos los extractos y recodificaciones de una sesión.

```sh
PY=work/asr-lab/env/bin/python
R=work/learning/prueba-04
"$PY" -m narracut.learning /ruta/crudo.wav "$R" --session obra-sesion-01 --render context
```

- Con `--repairs` se generan las propuestas de intervalos y el filtro conservador sin renderizar. `--render repairs` monta los empalmes del modelo sobre `boundary-blend`. Hereda los descartes 03, incluso los de audio sin palabras reconocidas.
- `--render guarded` veta descartes de 03 sin alineación, con actividad omitida o con un límite junto a voz. No se recomienda como montaje definitivo. Se preservan demasiados intentos.
- `--render context` usa la lectura larga y las repeticiones cercanas para revisar los casos dudosos. Guarda la primera propuesta en `context-initial/`. Si un hueco interior de al menos 350 ms contiene una pausa y actividad suficiente a ambos lados, vuelve a transcribir cada lado por separado con el segundo codificador. Exige coincidencia con la frase recuperada. En una repetición completa requiere otra toma descartada. Guarda las lecturas en `context/readings.json`, las decisiones en `context/context.json` y el borrador en `draft/edit.wav`. Esta variante parte de `repairs` y deja aparte el filtro `guarded`.

El primer detector marca huecos desde 120 ms con al menos 60 ms activos. Los avisos de `repairs/review.csv` tienen muestras de origen. Incluyen casos sin texto, límites con voz, huecos, candidatos en competencia y los empalmes propuestos. Las puntuaciones del clasificador no están calibradas. Una decisión puede fallar incluso cuando ambos reconocedores coinciden.

### Anotación y entrenamiento

La hoja de empalmes está separada del CSV de colas. Se genera sin mostrar respuestas. Para entrenar, elige una grabación destinada al entrenamiento y conserva aparte las pruebas independientes.

```sh
PY=.venv/bin/python
A=work/independent/ejecutor/short/utterances.json
D=work/learning/repairs-04
"$PY" -m narracut.learning.annotate_repairs "$A" ejecutor-original "$D/plantilla-nueva.json"
"$PY" -m narracut.learning.repairs fit "$A" "$D/training.json" "$D/replica-modelo"
"$PY" -m narracut.learning.splice work/ejecutor/input.wav "$A" "$D/training.json" "$D/replica-onda"
```

En cada fila, `first` es la primera palabra del intento y `resume` la primera de la toma conservada, con índices desde cero. Usa `action: "keep"` para repeticiones intencionales y deja `cut` en null. Para un descarte usa `action: "remove"` y `cut: [inicio, fin_exclusivo]` en muestras del crudo a 48 kHz. Anota el motivo tras escuchar las tomas adyacentes. Los casos pendientes quedan en blanco. Solo se aceptan candidatos representables y se protegen los centros de las palabras vecinas. El formato todavía requiere una sesión de entrenamiento por ejecución. La comprobación del identificador depende de declararlo correctamente.

Se escucharon fragmentos de Ejecutor y se seleccionaron 14 eliminaciones y 19 contraejemplos. La supervisión es asistida y sigue pendiente de aprobación. En la validación que excluye cada intervención por turno, la regresión logística seleccionó 7 de las 14 eliminaciones y ningún contraejemplo con umbral 0,8. La muestra es pequeña y seleccionada. La colocación usa el desplazamiento mediano de los límites anotados y busca un mínimo por debajo de −36 dBFS.

Un segundo modelo aprende a ordenar los mínimos de energía de la onda. En los 20 extremos anotados, excluyendo cada intervención completa, la mediana del error absoluto pasó de 2,5 a 7,5 ms, la media de 17,5 a 16,5 ms y el máximo de 75 a 65 ms. Se conservó el método de desplazamiento para el montaje. Ambos entrenamientos produjeron manifiestos idénticos en la réplica local.

### Variante experimental de reinicios

La versión 2 aprende dos señales adicionales a partir de la misma transcripción. Mide la pausa con resolución adicional hasta 50 ms y distingue un reinicio de varias palabras o una palabra funcional repetida de otros casos, como el énfasis en «muy muy bien». Conserva el umbral de 0,8 y las protecciones de voz, huecos y conflictos. El entrenamiento predeterminado y el modelo instalado siguen en la versión 1.

Para reproducir el ensayo en una carpeta nueva con los datos privados de Ejecutor, usa las variables de la sección anterior.

```sh
"$PY" -m narracut.learning.repairs fit "$A" "$D/training.json" "$D/reinicios-v2" --version 2
```

Para probar estos pesos en otra sesión añade la opción `--repair-model "$D/reinicios-v2"` a la orden de montaje. Cada manifiesto incluye una evaluación por intervención y otra por cinco bloques consecutivos de intervenciones. El escalado y el ajuste se repiten excluyendo el grupo completo. Si falta alguna clase en el entrenamiento de un bloque, el resultado por bloques queda en `null`.

| Validación en Ejecutor | Aciertos sobre 14 | Falsos descartes sobre 19 | Error de Brier |
| --- | ---: | ---: | ---: |
| Por intervención, versión 1 | 7 | 0 | 0,0978 |
| Por intervención, versión 2 | 8 | 0 | 0,0817 |
| Por bloques, versión 1 | 6 | 0 | 0,1108 |
| Por bloques, versión 2 | 8 | 0 | 0,1030 |

Las 33 etiquetas proceden de 30 intervenciones de una sola sesión y se usaron para explorar variantes. Este ensayo sirve para desarrollo. Con umbral 0,5, la detección por bloques bajó de 11 a 10 aciertos. Se mantuvo el umbral original. La referencia parcial recuperada de Ejecutor no se usó para entrenar ni como evaluación independiente.

En Jungle Juice se compararon los intervalos de `repairs` antes del análisis contextual. Los descartes coincidentes en el centro de cada unidad subieron de 5.304 a 5.312 y los descartes de material conservado se mantuvieron en 181. Al medir unidades completas apareció un intervalo parcial más, de 619 a 620. Tres de las cuatro propuestas adicionales ya aparecen en la edición 04 con contexto. Las ocho unidades adicionales corresponden solo a la etapa intermedia. Queda por evaluar la cadena completa con grabaciones inéditas.

### Medición por intervalos reales

El evaluador contrasta las muestras conservadas por cada montaje sobre el reloj de la fuente. Agrupa los intervalos solapados de la referencia, verifica el plan, el WAV, los manifiestos y las huellas de las decisiones. La referencia solo interviene en la evaluación agregada. Para reproducir la medición con los archivos privados, reconstruye el borrador intermedio en una carpeta nueva. Los WAV intermedios son regenerables.

```sh
D=work/learning/repairs-04
J=work/independent/jungle/short/utterances.json
W="data/training/Juego de la Selva bruto.wav"
P=work/learning/verifier-03/proposals
PY=.venv/bin/python
"$PY" -m narracut.audio.raw_edit "$W" "$J" "$D/repro-base" --decisions "$D/proposed/repairs.json"
"$PY" -m narracut.learning.evaluate_repairs work/learning/jungle "$J" "$P" "$D/model" "$D/proposed" "$D/guarded" "$D/repro-base" work/jungle-reference "$D/repro-informe.json" --context "$D/automatic-04"
```

| Variante | Descartes coincidentes | Conservados descartados | Precisión evaluable | Detección | Precisión pesimista |
| --- | ---: | ---: | ---: | ---: | ---: |
| 03 montado con el ensamblador actual | 5.292 | 178 | 96,75 % | 89,79 % | 95,16 % |
| 04 con seis reparaciones | 5.304 | 181 | 96,70 % | 89,99 % | 95,12 % |
| 04 con vetos conservadores | 4.046 | 68 | 98,35 % | 68,65 % | 97,66 % |
| 04 con contexto y segunda lectura de huecos | 5.330 | 181 | 96,72 % | 90,43 % | 95,14 % |

Las cifras de la tabla usan la mitad central de 35.970 unidades ASR, incluidos los marcadores sin palabras. La precisión evaluable excluye intervalos mixtos. La variante pesimista trata como fallos cualquier descarte ambiguo y cualquier centro parcial. De los 5.894 descartes de referencia, 564 no se retiraron completamente en la versión con contexto. Se descartaron 71 unidades ambiguas y quedaron 20 centros parciales. Al medir palabras enteras hay 171 intervalos parcialmente recortados que la referencia conserva completos. Una marca ASR aproximada puede explicar parte de esas divergencias. El análisis por intervalos no mide la atenuación de los fundidos.

Las métricas de 03 en su sección original cuentan la intención del clasificador. La tabla 04 mide el ensamblado efectivo e incluye los cortes interiores. El nuevo control estricto para futuros entrenamientos usa una cota binomial unilateral con ajuste por la rejilla de umbrales y cuenta los desconocidos como posibles errores. Puede abstenerse por completo. Los pesos 01 a 03 ya instalados conservan su calibración histórica. Las palabras son dependientes y la temperatura comparte datos de calibración, por lo que esta cota solo sirve como filtro.

### Qué queda por validar

Los tres análisis de Muse motivaron pruebas de frases completas, cadenas de reemplazo, consonantes suaves, segmentos sin texto, restos demasiado breves, límites de palabra, intervalos ambiguos y contaminación por sesión declarada. La auditoría comprueba ambos canales del montaje PCM16, incluidos los fundidos de 144 muestras. En el máster controla duración, picos, sonoridad y saltos entre segmentos. Los informes de escucha automática no autorizan una aprobación humana.

Jungle Juice ya había sido explorada. Las reglas de contexto y la lectura de huecos se diseñaron después de escuchar errores en esta obra. El experimento sigue abierto. Para una evaluación independiente hay que separar por sesión completa antes de entrenar, congelar pesos y reglas, obtener decisiones editoriales independientes y escuchar también los descartes y el material sin alertas. Auditar cada discrepancia y cada unión permite describir los errores observados en una edición concreta. Una muestra finita no garantiza que nunca ocurran errores en futuras obras.

## Etiquetas humanas recuperadas y cascada auditiva 05

El ensayo 05 corrige la supervisión de los tres modelos con la referencia parcial humana de Ejecutor y deja que Astra escuche solo las decisiones dudosas. Los umbrales 0,65, 0,75 y 0,8 se eligieron en Jungle Juice, que ya había influido en reglas anteriores. Las cifras son de desarrollo. El modelo instalado no cambia.

### Etiquetas desde la referencia parcial

`partial_reference` compara ventanas consecutivas de la alineación. Si una sola continuidad explica la onda, el tramo es conservado. Si un único corte la explica con correlación de al menos 0,95, el tramo intermedio es un descarte confirmado. Se reservan 10 ms a cada lado del corte. Los huecos que no se explican así quedan como desconocidos.

```sh
PY=work/asr-lab/env/bin/python
R=data/training/recuperado-2026-12-17/ejecutor
D=work/learning/labels-05
.venv/bin/python -m narracut.learning.partial_reference "$R/alineacion.json" "$R/referencia-parcial.flac" \
  work/ejecutor/input.wav work/learning/ejecutor/features.npz "$D/etiquetas.json" \
  --assisted work/independent/ejecutor/release/plan.json
```

Se confirmaron 1.082 cortes, 1.818,9 s retirados y 15.025 unidades: 12.156 conservadas, 2.869 descartadas y 20.215 desconocidas. El plan asistido con el que se entrenaron 01, 02 y 03 conservaba 341 unidades que el humano cortó, sobre todo apartes, interjecciones y frases enteras, y cortaba 89 que el humano conservó, casi siempre por elegir otra toma. Su detección frente al humano es del 88,1 % y su precisión del 96,6 %.

#### Segunda pasada fina (etiquetas v3)

`--refine 0.125` vuelve a buscar, por correlación de onda, trozos de 125 ms de la referencia dentro de cada tramo que no explica un solo corte. Un trozo cuenta si su correlación llega a 0,95, ningún otro punto llega a 0,9 y el mapa sigue siendo monótono. Entre trozos consecutivos se aplica la misma regla de una continuidad o un corte. `--units-rate` indica la frecuencia de las marcas de las unidades cuando el crudo de la alineación tiene otra.

```sh
.venv/bin/python -m narracut.learning.partial_reference "$R/alineacion.json" "$R/referencia-parcial.flac" \
  "$R/crudo-16k.flac" work/learning/ejecutor/features.npz work/learning/labels-06/ejecutor-human-v3.json \
  --units-rate 48000 --refine 0.125
```

`crudo-16k.flac` es el crudo de 16 kHz contra el que se calculó la alineación, copiado muestra a muestra de `audio_work`. Usarlo en lugar de remuestrear el WAV de 48 kHz explica 15 cortes más. Con la pasada fina, v3 tiene 12.437 unidades conservadas, 3.177 descartadas y 19.626 desconocidas: 591 etiquetas más que v2, 308 de ellas descartes, sin ninguna que cambie de conservar a descartar o al revés. Dentro de la hora y media que cubre la referencia quedan unas 380 desconocidas. Aplicada a los 1.105 tramos con corte que ya explicaba la primera pasada, la fina coincide en 3.510 unidades y discrepa en una.

Reentrenar los tres modelos con v3 no mejora Jungle Juice. Con las mismas pérdidas, la cadena completa retira unos 80 descartes menos cerca de 164 unidades conservadas eliminadas y queda igual cerca de 205. Sin la pasada fina el resultado es casi idéntico, así que la diferencia viene de los descartes adicionales que revela el crudo de 16 kHz. Son cortes humanos reales de Ejecutor que acercan el modelo al estilo de ese montaje, más agresivo que la referencia de Jungle Juice. El candidato sigue siendo h2. Para que más etiquetas de una sesión ayuden, hacen falta ejemplos de otros montajes.

| Cadena completa en Jungle Juice | 0,5 | 0,65 | 0,75 |
| --- | ---: | ---: | ---: |
| h2, etiquetas v2 | 5.406 · 205 · 488 | 5.322 · 164 · 572 | 5.182 · 134 · 712 |
| h3, etiquetas v3 | 5.445 · 225 · 449 | 5.351 · 186 · 543 | 5.223 · 161 · 671 |
| h3b, 16 kHz sin pasada fina | 5.435 · 216 · 459 | 5.344 · 185 · 550 | 5.249 · 160 · 645 |

Cada celda da descartes coincidentes, conservados descartados y no retirados. Los modelos y las cadenas están en `work/learning/labels-06`.

Los tres entrenadores aceptan `--human` con el `.npy` resultante. Las unidades desconocidas conservan la etiqueta asistida y el manifiesto registra cuántas cambiaron. `boundaries predict` acepta `--blend-threshold` y la orden principal también. 0,5 reproduce 03 y 04.

```sh
E=work/learning/ejecutor; REL=work/independent/ejecutor/release; H="$D/etiquetas.npy"
"$PY" -m narracut.learning.train "$E" "$REL" "$D/model-01" --human "$H"
"$PY" -m narracut.learning.verifier fit "$E" work/learning/verifier-02/ejecutor "$REL" "$D/model-02" --human "$H"
"$PY" -m narracut.learning.boundaries fit "$E" work/learning/verifier-02/ejecutor \
  work/learning/verifier-03/ejecutor "$REL" "$D/model-03" --human "$H"
```

Los tres entrenamientos y las predicciones de Jungle Juice tardan unos 40 s. La cadena completa de decisiones, con reparaciones, contexto y segunda lectura de huecos, tarda 32 s. Un control reentrenado sin `--human` reproduce las cifras de 03 y 04.

| Cadena completa en Jungle Juice | Descartes coincidentes | Conservados descartados | No retirados |
| --- | ---: | ---: | ---: |
| 04 en producción, umbral 0,5 | 5.330 | 181 | 564 |
| Control, umbral 0,75 | 5.034 | 158 | 860 |
| Etiquetas humanas, umbral 0,5 | 5.406 | 205 | 488 |
| Etiquetas humanas, umbral 0,65 | 5.322 | 164 | 572 |
| Etiquetas humanas, umbral 0,75 | 5.182 | 134 | 712 |

Con las mismas pérdidas, la supervisión humana retira unos 210 descartes más. En el punto de producción las etapas de reparación y contexto ya compensaban parte de la diferencia.

### Escucha por pares

`adjudicate` monta dos versiones del pasaje, con y sin el corte propuesto, en orden aleatorio determinista. Astra elige la que publicaría el narrador y cita lo que oye. Se comprueba la cita contra las palabras de la ventana. La caché usa la versión del prompt, el modelo, el esfuerzo, la huella del crudo y los intervalos conservados de esa ventana, así que un cambio del montaje fuera de ella no repite la escucha. Hay tres consultas simultáneas, reintentos con espera creciente y cancelación. Cada resultado guarda la latencia, los tokens y los segundos de audio.

La vía `proxy` usa OPENAI_API_KEY o el CLIProxy configurado para Sona, con `store=false`, y rechaza respuestas que declaren cero tokens de audio. La vía `codex` usa la cuenta de ChatGPT iniciada en Codex. El 17 de diciembre esa cuenta estaba sin créditos y rechazó los turnos sin procesar audio.

```sh
.venv/bin/python -m narracut.learning.adjudicate CRUDO.wav UTTERANCES.json DECISIONES.json \
  CASOS.json SALIDA.json --transport proxy --workers 3
```

En 575 casos dudosos de Jungle Juice, con una mediana de 3,3 s y unos 900 tokens por escucha:

| Veredicto de Astra | Referencia corta | Mixto | Referencia conserva |
| --- | ---: | ---: | ---: |
| Cortar, certeza alta | 365 | 76 | 29 |
| Conservar, certeza alta | 12 | 0 | 44 |
| Cortar, certeza media | 23 | 0 | 4 |
| Conservar, certeza media | 9 | 2 | 7 |

En una muestra equilibrada de 48 casos, Astra eligió cortar en 8 de los 24 que la referencia conserva. Por sus citas («es un, es un idiota», «que, que», una frase leída dos veces) varios parecen reinicios que quedaron en el limpio. Hay que escucharlos para decidirlo. En la caché anterior de la revisión 04, «mantener con certeza alta» coincidió con la referencia en 202 de 224 avisos, y 14 de las diferencias eran otra copia de la misma repetición. Sus propuestas abiertas de cortar o restaurar acertaron 28 de 76 y 4 de 31 veces. La comparación por pares es una pregunta más fácil para el modelo.

### Cascada

`cascade` aplica la política `cascade-v2`. Lo que el modelo conserva incluso con umbral 0,25 o corta igual con 0,9 no se escucha. En la franja intermedia se escucha el corte más amplio. Un «conservar» con certeza alta recupera la intervención. Un «cortar» con certeza alta, cita verificada y puntuación local de al menos 0,8 se aplica con la extensión del umbral 0,75. Si esa extensión no es la escuchada, necesita su propia escucha. El resto va a una persona con la recomendación, la cita y el intervalo exacto en `cascada.csv`, y como puntos en un `pendientes.csv` que Sona puede abrir.

```sh
"$PY" -m narracut.learning /ruta/crudo.wav work/learning/nueva --session obra-sesion-01 \
  --model "$D/model-01" --verifier "$D/model-02" --boundary-model "$D/model-03" \
  --blend-threshold 0.65 --render cascade
```

`--cascade` consume los límites de la cuenta y no aprueba la entrega. Las escuchas quedan en `cascade-listen/` y las decisiones en `cascade/`.

| Jungle Juice | Coincidentes | Conservados descartados | No retirados | Para una persona |
| --- | ---: | ---: | ---: | ---: |
| 04 en producción | 5.330 | 181 | 564 | decisiones sin escuchar |
| Etiquetas humanas, umbral 0,65 | 5.322 | 164 | 572 | — |
| Con cascada | 5.270 | 138 | 624 | 238 casos, 41,7 min |
| Con cascada tras resolver la cola | — | 95 | 312 | — |

Frente a 04 se recuperan intervenciones en 20 casos de pérdida de habla y se retiran 37 que faltaban. Hay una eliminación nueva. Los ejemplos de escucha están en `work/learning/labels-05/ejemplos`. Con un coste de 4 o más a 1 entre quitar habla y dejar un resto, la cascada es la mejor variante medida. Si quitar habla cuesta poco más que un resto, conviene el umbral 0,65 sin escucha.

### Respiraciones entre palabras

Los modelos por palabra no ven el audio entre palabras, así que nunca aprendían a quitar las inhalaciones, que son la corrección más frecuente. `breath_cuts` crea una fila por hueco de 60 ms a 2,5 s entre palabras consecutivas, con nivel, forma espectral y duración. Aprende de la referencia parcial: un hueco es descarte si un corte confirmado cae dentro, y conservado si lo cubre un tramo conservado. Los huecos junto a cortes de contenido quedan fuera. Los bordes usan la mediana humana: 11 ms después de la palabra anterior y 49 ms antes de la siguiente.

```sh
PY=.venv/bin/python
R=data/training/recuperado-2026-12-17/ejecutor
"$PY" -m narracut.learning.breath_cuts fit work/independent/ejecutor/short/utterances.json \
  "$R/crudo-16k.flac" work/learning/labels-06/ejecutor-human-v3.json work/learning/labels-06/respiraciones.json
"$PY" -m narracut.learning.breath_cuts apply work/learning/labels-06/respiraciones.json \
  work/independent/ejecutor/short/utterances.json "$R/crudo-16k.flac" PROYECTO --after 328.4
```

En Ejecutor hay 538 huecos cortados y 141 conservados con etiqueta. Con validación por bloques, la regresión logística corta con probabilidad de al menos 0,9 con un 99,4 % de precisión y un 95 % de exhaustividad en los huecos de nivel normal. La mitad de los bordes cae a menos de unos 25 ms del humano, y la superposición mediana con su corte es de 0,81. Los sonidos sin texto más fuertes que las palabras vecinas son ambiguos: el editor cortó 18 y conservó 20. Por eso van a revisión y no se cortan solos. `apply` necesita Sona cerrado, guarda el estado anterior con el sufijo `.antes` y no toca los huecos a menos de 3 s de una edición humana.

### Correcciones en Sona

`corrections` convierte un proyecto revisado en etiquetas para `--human`. Cada vez que se exporta un montaje, Sona guarda una foto del estado final en `entrenamiento/<fecha>-<persona>.json` del proyecto, y el servidor de colaboración la reúne desde todos los equipos. Pasa esa foto en lugar del proyecto para sacar las etiquetas de esa versión: `.venv/bin/python -m narracut.learning.corrections PROYECTO/entrenamiento/20261220-153000-brahiam.json PROYECTO/features/features.npz correcciones.json`. Solo cuentan los audios cortados o restaurados por una persona, los bordes movidos y los avisos confirmados. Se clasifican como `remove`, `restore`, `start_later`, `end_earlier`, `start_earlier`, `end_later` y `confirm`. Las decisiones automáticas y los veredictos de Astra quedan como desconocidos. Se calculan desde el estado guardado, así que deshacer y rehacer quedan reflejados.

```sh
.venv/bin/python -m narracut.learning.corrections PROYECTO work/learning/obra/features.npz correcciones.json
```

Los cortes de `automatico.json` y los que Astra aplica por su cuenta, guardados en `astra` dentro de la sesión, forman parte del punto de partida y nunca cuentan como decisiones humanas. Si el montaje tiene carpeta `colaboracion`, se usa el historial combinado de todas las personas.

### Edición por tramos de Ejecutor y cortes exactos 06

En la revisión por tramos de diciembre se editaron 56 avisos de la parte sin etiquetar de Ejecutor. `corrections` produjo 114 correcciones y 995 unidades nuevas, 792 conservadas y 203 descartadas, sin contradicciones con v2 ni v3. Reentrenados con esas unidades sobre v2 (`h4`) y sobre v3 (`h4b`), los modelos no superan a h2 en Jungle Juice con pérdidas iguales. Las diferencias, de unos 25 descartes en un sentido u otro, están dentro de la variación medida entre bloques. El candidato sigue siendo h2. `h5` añade, donde no hay etiqueta humana, las unidades que Astra o una persona escucharon, con el montaje tras `finalize` (`ejecutor-final-v5`, 8.293 unidades). Retira unos 45 descartes más que h2 entre 197 y 227 conservados descartados, pero unos 19 menos cerca de 185, así que tampoco sustituye a h2 en el punto de producción.

| Cadena completa en Jungle Juice | 0,5 | 0,65 | 0,75 |
| --- | ---: | ---: | ---: |
| h2, etiquetas v2 | 5.406 · 205 · 488 | 5.322 · 164 · 572 | 5.182 · 134 · 712 |
| h4, v2 y tramos | 5.462 · 218 · 432 | 5.391 · 193 · 503 | 5.306 · 169 · 588 |
| h4b, v3 y tramos | 5.493 · 227 · 401 | 5.416 · 195 · 478 | 5.349 · 179 · 545 |
| h5, cierre automático | 5.496 · 227 · 398 | 5.435 · 197 · 459 | 5.346 · 185 · 548 |

En esos 56 avisos, cuando Astra pidió cortar con certeza alta el editor cortó en 27 de 28. Cuando dijo mantener con certeza alta, no tocó nada en 15 de 15. El problema era la ubicación: la cita no siempre se encuentra en la transcripción y el aviso abarca toda la intervención. La escucha `paired-v4` recibe las palabras del crudo numeradas con su inicio y devuelve `cortes` como rangos de palabras o huecos entre ellas. El ASR por frases ya marca con «...» las palabras truncadas. Sona los convierte en muestras: un rango llega hasta 30 ms antes de la palabra siguiente y un hueco usa los márgenes aprendidos de las respiraciones.

Se volvió a escuchar el montaje anterior a la edición de esos 56 avisos. En 28 de los 31 que tenían cortes de Astra o del editor, los cortes de Astra quitarían menos de 0,15 s de audio que el editor conservó, y en 23 menos de 0,05 s. El inicio cae a una mediana de 45 ms del corte humano. Fallaron un rango de 7,8 s que incluía la toma buena, un corte adicional de 0,65 s y un hueco equivocado. Por eso Sona solo aplica sola una propuesta con certeza alta, sin duda y cortes de hasta 2,5 s, una vez por aviso, y vuelve a escuchar el resultado. Es una medida de desarrollo sobre la misma sesión.

### Audio nuevo de varias horas

El cierre recomendado está ahora en [Leer y escuchar la grabación completa](#09--leer-y-escuchar-la-grabación-completa). Esta sección describe el método anterior, disponible con `finalize --cola`.

La cadena exige WAV de 48 kHz y 16 bits. Un original de 24 o 32 bits, u otra frecuencia, se convierte antes con dither, y esa copia es el crudo del montaje y de la exportación. Con los modelos h2 y las respiraciones de Ejecutor:

```sh
ffmpeg -i /ruta/original.wav -af aresample=48000:dither_method=triangular -c:a pcm_s16le /ruta/obra.wav
PY=work/asr-lab/env/bin/python; D=work/learning/labels-05; OUT=work/learning/obra
"$PY" -m narracut.learning /ruta/obra.wav "$OUT" --session obra-sesion-01 \
  --model "$D/model-01h2" --verifier "$D/model-02h2" --boundary-model "$D/model-03h2" \
  --blend-threshold 0.65 --render cascade
.venv/bin/python -m narracut.studio.prepare "$OUT" --breaths work/learning/labels-06/respiraciones.json
.venv/bin/python -m narracut.studio.finalize "$OUT" --cola --wait 30
```

`finalize --cola` cierra el montaje sin una persona: Astra escucha cada aviso y se aplican sus cortes y recuperaciones exactos, salvo los de certeza baja. Después vuelve a escuchar lo que cambió, hasta tres veces. Un revisor de texto lee lo que queda en el montaje, sabiendo que es la voz de un resumen de anime para YouTube, y marca frases incompletas, repetidas, falsos comienzos y mensajes al editor. Cada marca se escucha con su nota y se corrige igual. Nunca toca audio que una persona confirmó. El informe queda en `cierre.json`, con los avisos que siguen abiertos, que suelen ser detalles de una sílaba o una consonante para la escucha humana final.

`finalize` edita como el colaborador «Astra» en `colaboracion/`, así que se puede abrir el montaje en Sona y seguir editando mientras trabaja: los cambios de cada uno se combinan y lo que una persona confirma no se toca. Si Astra se queda sin cuota, guarda lo escuchado, marca `cierre.json` como `pausado` y sale con código 75; con `--wait 30` reintenta cada 30 minutos y sigue donde quedó. Las respuestas del revisor de trama quedan en `trama/` para no repetirlas.

Con `--cola` nadie revisa después de Astra. No puede responder «revisar»: decide como editor del video qué pertenece a un resumen de anime para YouTube (la narración de la trama y lo que se dice al público) y qué no (tomas fallidas o repetidas, frases abandonadas, conversaciones con otras personas, instrucciones al editor, ruidos, silencios muertos, divagaciones). Sus cortes y recuperaciones exactos se aplican con cualquier certeza y duración, incluido un aviso entero, y un «mantener» queda resuelto aunque dude. Los avisos que una escucha anterior dejó abiertos se vuelven a escuchar para decidirlos; los ya resueltos se quedan. Un corte decidido también quita los restos que quedan junto a un corte anterior, aunque la mayor parte del tramo ya no se oiga, y una decisión ya hecha sobre el audio actual cuenta como resuelta. Si Astra se contradice sobre el mismo audio, cortar y después recuperar, el audio se queda.

La revisión de trama añade avisos a la cola y eso cambia la clave del proyecto: los registros con la clave anterior dejan de leerse y Astra abre uno nuevo con el estado completo. No edites en Sona mientras dura esa última etapa y vuelve a abrir el proyecto cuando `finalize` termine.

`prepare` deja la cola junto al borrador, escribe `palabras.json` para los cortes exactos y corta las respiraciones seguras desde una copia de 16 kHz. Después se abre `$OUT` en Sona con la revisión automática activada. En una hora de Ejecutor, la cadena con la cascada tardó 7 min, con un pico de 3,5 GB, igual que en 6 min de audio, y `prepare` 3 s. Quedaron 60 avisos. Las dos rondas de escucha de Sona tardaron 2 min: Astra resolvió 36, 14 de ellos con su propio corte, y dejó 24 para una persona. Son modelos entrenados con Ejecutor, así que la proporción es optimista para otra sesión.

### Errores que quedan

`taxonomy` nombra cada discrepancia a partir de las transcripciones y los tiempos. Tarda poco más de un segundo.

```sh
.venv/bin/python -m narracut.learning.taxonomy work/learning/jungle/features.npz \
  work/independent/jungle/short/utterances.json PLAN.json work/jungle-reference taxonomia.json
```

| Unidades en Jungle Juice | 04 | Cascada |
| --- | ---: | ---: |
| Descartada; la referencia conserva dos copias casi idénticas | 70 | 51 |
| Descartada; el montaje conserva otra copia de la repetición | 56 | 43 |
| Descartada; elección entre palabras cortas repetidas | 23 | 17 |
| Palabra descartada sin otra copia cercana | 25 | 16 |
| Frase descartada sin otra copia cercana | 7 | 11 |
| Aparte o frase sin repetición cercana no retirada | 229 | 267 |
| Fragmento breve no retirado | 112 | 110 |
| Otra copia de la misma repetición no retirada | 80 | 102 |
| Prefijo interior no retirado | 77 | 73 |
| Interjección no retirada | 35 | 31 |
| Resto truncado no retirado | 29 | 36 |

Solo 32 de las 181 unidades conservadas que descarta 04 son pérdidas sin otra copia cercana. En la cascada son 27, aunque las frases suben de 7 a 11. Las palabras de hasta 7 caracteres solo cuentan como copia si se repiten a menos de 3 s. El modelo solo corta finales de intervención, por lo que no alcanza los prefijos interiores. Las listas de 04 cubrían 36 de los 75 eventos de habla descartada y 127 de las 545 unidades de contenido no retiradas. Los apartes son la principal ambigüedad: el limpio conserva comentarios humorísticos al público y retira comentarios sobre la grabación.

La marca 01:05:55.289 está en tiempo del crudo, al final de «mitad.» y antes de «Lo». Ese hueco de 255 ms ronda los −42 a −47 dBFS. Medida en el montaje o en el limpio caería dentro de otras palabras.

En un extracto de 10 min, la cadena desde el crudo tarda 47,1 s en este M4, unas 12,7 veces el tiempo real, con un pico de 2,45 GB. La segunda codificación ocupa el 38 %. La escucha añade unos 40 s por cada 10 min con tres consultas a la vez.

Los datos que más ayudarían son una sesión nueva con edición humana completa para medir la generalización, decisiones humanas sobre apartes humorísticos y comentarios técnicos, y escuchas humanas de los casos en que Astra y la referencia discrepan.

## Edición terminada de Para no morir y checkpoint 07

La edición de `para-no-morir-2` terminó el 2026-12-19. Los 523 avisos que seguían abiertos se cerraron con el veredicto `Descartado`, con autor `Cierre`. El cierre no tocó el montaje. `corrections.collect` ignora esos cierres porque nadie los escuchó. La instantánea `entrenamiento/*-brahiam-final.json` guarda el montaje final: 5.832 tramos y 4,19 h de 6,9 h.

Es la primera sesión nueva con edición humana completa y sirve para medir h2 de forma independiente. Son 70.042 unidades: el montaje final conserva 53.812 y corta 16.121.

- El plan inicial de h2 cortó con precisión 0,995 y detección 0,690. Cortó 53 palabras que el montaje conserva y dejó 4.991 sin retirar.
- El AUC por palabra fue 0,941 en multimodal y 0,936 en tiempo+texto.

Los experimentos de `work/learning/labels-07` entrenan model-01 con las etiquetas humanas de Ejecutor más el primer 70 % de esta sesión.
- Evaluación: el último 22 % de la sesión.
- Reparto de Ejecutor: dentro del tramo etiquetado.
- Comparación: con `decide` a la misma precisión que h2 a 0,65.
- No se usaron créditos de Astra.

| Multimodal, último 22 % | Precisión | Detección |
| --- | ---: | ---: |
| h2 a 0,65 (producción) | 0,985 | 0,707 |
| h6: etiquetas del montaje final | 0,985 | 0,602 |
| h6b: solo cortes hasta el final de la frase | 0,987 | 0,572 |
| h6c: h2 ajustado con etiquetas de h6b | 0,985 | 0,506 |
| h7b: régimen de h2 (plan asistido + humanas v2) con esta sesión | 0,986 | 0,441 |
| h2 más lo que h6b corta con certeza ≥ 0,995 | 0,982 | 0,710 |

Por palabra, el modelo nuevo ordena mejor que h2: AUC 0,987 frente a 0,953. Aun así, ninguna variante supera a h2 con la política de producción, que corta del final de una frase hacia atrás. Tampoco certifican una precisión de 0,995: `strict` queda en 1,01. h2 sigue en producción.

Las causas probables son dos:
- Las etiquetas humanas de Ejecutor solo cubren unos 15.000 de sus 35.000 unidades. h2 completó el resto con el plan asistido, que solo existe en el SSD externo.
- Muchos cortes del montaje son interiores, y model-01 no puede representarlos.

Con el SSD conectado se probó también h7b, el régimen completo de h2 más esta sesión, y tampoco lo supera. Recalculado con el mismo código de la tabla, h2 reproduce exactamente sus predicciones guardadas, así que la evaluación no es la causa.

Esta prueba favorece a h2. El montaje partió de su plan, y las personas oyen lo que queda en el montaje, no lo que h2 ya cortó. Por eso las etiquetas «conservada» están escuchadas, pero muchas «cortada» son decisiones de h2 que nadie oyó. Las correcciones humanas explícitas son 3.475 unidades cortadas que h2 dejó y solo 64 restauradas.

Medido solo con lo fiable, el resultado es este:
- Al sumar a h2 lo que corta el modelo nuevo, cada dos descartes humanos recuperados se cortan una palabra conservada y escuchada. h6b, a 0,98, recupera 66 y corta 33.
- Sirve como lista de avisos que Sona proponga escuchar. No sirve como corte automático.

Para subir la precisión automática hace falta lo siguiente:
- Sesiones nuevas editadas por personas.
- Que alguien escuche una muestra de los cortes que hizo el modelo, para que también cuenten como etiquetas.
- Más ejemplos de cortes interiores para `repairs`.

## 08 · Priorizar escuchas de cortes omitidos en Windows

`review_rank` crea un CSV aparte para escuchar lo que quedó en el borrador. No modifica el montaje, la cola de Sona ni los pesos de h2. Usa un proyecto con `features`, `prosody`, `proposals` y `draft` de la misma ejecución. Para entrenar, genera el JSON y el NPY juntos con `corrections` a partir de la instantánea revisada y conserva ambos archivos juntos.

```powershell
$L = 'work/learning'
$P = "$L/para-no-morir-2"
$D = "$L/labels-08-$(Get-Date -Format yyyyMMdd-HHmmss)"
uv run --no-sync python -m narracut.learning.corrections $P/entrenamiento/20261219-190838-brahiam-final.json $P/features/features.npz $D.json
uv run --no-sync python -m narracut.learning.review_rank fit $P $D.json $D
uv run --no-sync python -m narracut.learning.review_rank rank $L/win-local-1222 $D $D/excerpt.csv
```

LightGBM aprende qué palabras del borrador cortó una persona. Usa las puntuaciones de h2, las medidas de voz y el contexto de dos unidades a cada lado. Una palabra sin corrección registrada cuenta como ejemplo negativo solo para ordenar la escucha. El primer grupo de 50 intervenciones mantiene el orden del máximo de `blend` entre las palabras conservadas. En las demás se suma el máximo riesgo estimado y la mitad del máximo de `blend`. Las columnas de tiempo indican el intervalo en el original a 48 kHz.

En Para no morir 2 se entrenó con 40.543 unidades del primer 70 % de las intervenciones. El último 22 % contiene 1.522 intervenciones con material conservado, 133 con algún corte humano. La sección final también se consultó para comparar variantes, así que es una medición de desarrollo. La duración suma los intervalos propuestos en el crudo y excluye el tiempo de operación.

| Primeras 100 escuchas | Intervenciones con corte humano | Unidades que se cortaron a mano | Audio |
| --- | ---: | ---: | ---: |
| Orden por máximo de blend | 30 | 83 | 170,15 s |
| Prioridad 08 | 32 | 122 | 158,78 s |

Con 200 escuchas ambos órdenes encuentran 55 intervenciones corregidas. El nuevo reúne 225 unidades cortadas frente a 174. Se necesita otra grabación revisada para comprobar si la mejora se mantiene. Las puntuaciones no autorizan cortes automáticos.

## 09 · Leer y escuchar la grabación completa

Hasta aquí Astra solo escuchaba los avisos del modelo local. En Para no morir 2 eso dejaba 822 cortes con palabras para las personas, unos 16 minutos de audio repartidos en 4,4 h de montaje, y la única forma de encontrarlos era oírlo entero: unas 8 h de trabajo entre dos editores. `narracut.studio.readthrough` cambia el planteamiento, y `finalize` lo usa por defecto:

1. **Dos lecturas de todo el crudo.** Astra recibe el audio y las palabras numeradas en ventanas de 400 palabras y dice cuáles sobran. La segunda lectura usa otras ventanas y otras instrucciones. Solo se corta lo que quitan las dos.
2. **Escucha final del montaje**, de principio a fin, con arreglos exactos.
3. **Empalmes de oído.** Cada empalme nuevo se escucha y, si suena mal, se prueba otro punto de corte.
4. **La cola queda solo con las dudas:** desacuerdos entre lecturas, arreglos con certeza menor de 95 y empalmes graves.

Lo que una persona editó o confirmó no se toca. Las respuestas se guardan en `lectura/`, así que una pausa por cuota continúa donde quedó. Las dudas viajan en el archivo `.escuchas` de Astra y no cambian la clave del proyecto: se puede seguir editando en Sona mientras tanto.

```sh
"$PY" -m narracut.learning /ruta/obra.wav "$OUT" --session obra-sesion-01 \
  --model "$D/model-01h2" --verifier "$D/model-02h2" --boundary-model "$D/model-03h2" \
  --blend-threshold 0.65 --render cascade-local
.venv/bin/python -m narracut.studio.prepare "$OUT" --breaths work/learning/labels-06/respiraciones.json
.venv/bin/python -m narracut.studio.finalize "$OUT" --wait 30
```

`--cola` conserva el método anterior, `--revisar` deja la cola a una persona y `--local` trabaja sin nube. El coste ronda los 2,2 millones de tokens de entrada por cada 3,4 h de crudo, más los empalmes. Una sesión de 7 h puede agotar la cuota de audio de una cuenta.

### Prueba con otro editor

El método se ajustó con la parte de Brahiam (0:00–3:27 del crudo) y se congeló antes de ejecutarlo en la de Mark (3:27–6:53). El criterio se escribió antes. Un juez independiente, gemini-3-flash, oyó a ciegas y en orden aleatorio los 204 puntos donde el texto difiere del montaje humano. Distinguió 27 de 30 errores conocidos y no prefirió el equivocado en ninguno.

| Parte de Mark, 2,15 h de montaje | Palabras sobrantes | Palabras que faltan |
| --- | ---: | ---: |
| h2 y respiraciones | 2.242 | 23 |
| Con Astra en los avisos (método anterior) | 1.574 | 41 |
| Lectura completa | 368 | 449 |

- **Criterio 1, no ser peor que las personas: se cumple.** Hay 10,7 errores graves por hora frente a 14,4 del montaje humano. El límite superior de la diferencia es +2,3 y el máximo admitido era +3.
- **Criterio 2, reducir los sobrantes un 80 % frente al método anterior: no se cumple.** Se quedó en el 76,6 %.
- **Juez secundario.** Astra, que no es independiente, prefirió el sistema 85 a 62, pero su límite del criterio 1 fue +3,26. Señaló empalmes bruscos.
- **Palabras que faltan.** De las 449, 203 se vuelven a decir cerca. Las otras 246 no están en otra parte del montaje; entre ellas hay comentarios al público.
- **Cola.** 44 avisos y 6,1 min con contexto, el 4,8 % del montaje. Contiene cerca de la mitad de los errores graves del sistema, no todos.

La escucha de empalmes se añadió después de esa prueba. Repetida sobre la misma parte, los dos jueces cumplen el criterio 1 (diferencias de −5,6 y −9,8 errores por hora) y prefieren el sistema 61 a 45 y 98 a 57. Los empalmes nuevos tienen fallos notables con la misma frecuencia que los humanos: 13 % y 13 % según Astra, 11 % y 13 % según Gemini. Es una comprobación posterior, no otra prueba a ciegas.

En Windows, 40 min de crudo de esa parte pasaron por la cadena completa sin nadie: 9,5 min de proceso local y unos 7 de Astra. Quedaron 25 palabras sobrantes de 504 y 7 dudas. La escucha final y los empalmes los hizo gemini-3-flash con `--oyente`, porque la cuota de Astra se agotó.

**Segunda prueba registrada: no superada.** Se hizo con Jungle Juice, cuya edición humana nunca pasó por h2. El crudo está en el SSD, así que se ejecutó la variante solo con texto, sin audio, escucha final ni empalmes. Falló los cuatro criterios fijados antes de empezar:

| Jungle Juice, solo texto | Resultado | Criterio (límite superior del 95 %) |
| --- | ---: | ---: |
| Palabras sobrantes | 1.757 (hasta 1.909) | < 572 |
| Palabras perdidas que no se repiten cerca | 3,98 % (hasta 5,65 %) | ≤ 1,25 % |
| Cola | 31,5 % | ≤ 6 % |
| Errores graves por hora frente al humano | +72,6 (hasta +91,7) | < +3 |

Esa noche el servicio respondía mucho peor. Las mismas peticiones sobre 2.000 palabras de Ejecutor, contestadas horas antes con un 97,6 % de detección y un 98,3 % de precisión, dieron 84,0 % y 79,8 % al repetirlas, con unas diez veces más tokens de salida. `gpt-6.2-astra` y `gpt-6.2-sol` tampoco pasaron de 86 % y 88 %. Por eso el resultado no separa el método de la obra, pero sí prueba que el cierre depende de cómo responda Astra ese día. Hay que repetir la prueba, registrada de nuevo, cuando el control de Ejecutor vuelva a sus cifras.

De ahí sale una protección. En las ejecuciones buenas las dos lecturas discrepan en el 1,7 % y el 7 % de lo que quitan. En la mala, en el 33 %. Por encima del 15 %, `finalize` no toca el montaje, descarta las respuestas y termina como `inestable`. El umbral sale de esas tres ejecuciones.

**Qué demuestra y qué no.** En una grabación y un narrador, con el servicio respondiendo bien, el montaje automático iguala al humano según jueces automáticos, y sus dudas ocupan en torno al 5 %. No está demostrado en otra obra ni con una escucha humana a ciegas, y el montaje de Mark partió del plan de h2. Hasta entonces conviene oír el montaje entero.

Las personas también dejan repeticiones. La escucha final encontró en la parte de Brahiam 27 errores, 17 de ellos presentes en el montaje entregado. El de 9:40, «¿Cómo viene su adaptación… ¿Cómo se está adaptando al grupo?», fue uno.

### Lector local

`narracut.learning.reader` ajusta tres mmBERT-base que leen 600 o 1.200 palabras a la vez, con las pausas, los estados de audio y las 31 medidas. Entrena en la RTX 3070 con unos 5,7 GB y predice 7 h de crudo en unos 16 s.

```powershell
$L = 'work/learning'; $D = "$L/labels-07"
uv run --no-sync python -m narracut.learning.reader fit $L/reader-01 `
  --session $L/ejecutor work/independent/ejecutor/short/utterances.json $L/labels-05/ejecutor-human-v2.npy `
  --session $L/para-no-morir-2/features $L/para-no-morir-2/palabras.json $D/para-no-morir-2-final.npy
uv run --no-sync python -m narracut.studio.finalize $L/mi-obra --local $L/reader-01
```

Para mejorarlo, añade un `--session` por cada grabación terminada y vuelve a entrenar. `fit` valida por bloques y guarda los umbrales de corte y de duda en `reader.json`.

| Parte de Mark, sin haberla visto | AUC | Sobrantes | Faltan |
| --- | ---: | ---: | ---: |
| h2 | 0,851 | 2.242 | 23 |
| Lector y h2, corte de 0,95 en validación | 0,980 | 741 | 823 |
| Lector y h2, corte de 0,98 | 0,980 | 1.344 | 265 |

Con el corte de 0,98 y las dudas desde 0,2, una persona oiría cerca del 37 % del montaje y quedarían unas 240 palabras sobrantes. Es la opción sin conexión. No cierra un montaje sin revisión. `reader-01`, entrenado después con las dos sesiones completas, ya no tiene una parte reservada para medirlo; en Windows cerró un tramo de 40 min en menos de un minuto y dejó en la cola el 31 % del montaje.

### Lo que no funcionó

- **Un segundo revisor solo de texto:** no mejoró la primera lectura.
- **Entrenar el lector con las etiquetas de Astra:** 20.000 palabras más de Ejecutor bajaron la detección de 0,795 a 0,776 con precisión de 0,98.
- **Repeticiones sintéticas y Qwen3-4B con QLoRA:** por debajo de mmBERT o sin ganancia apreciable.
- **Una regla fija para el punto de corte:** ninguna superó a las demás. Escuchar y elegir bajó los empalmes graves de 43 a 20 de 160 al volver a puntuarlos.
