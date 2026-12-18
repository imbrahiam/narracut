# NarraCut · Plan de producción

Objetivo de entrega: cero errores conocidos y cero dudas pendientes. La escucha humana y las pruebas con obras nuevas siguen siendo necesarias para estimar los errores que pasan inadvertidos. Registrar por separado cobertura de revisión, errores por hora y discrepancias con el montaje de referencia.

## 1. Preparar contexto antes de abrir una sesión

Conservar originales, comprobar huellas, transcribir, localizar tomas repetidas y preparar el índice de personajes, alias, obra y capítulo con sus fuentes. Entregar al agente el fragmento, contexto anterior y posterior, candidatas alternativas y una hoja de imágenes relevante. Reutilizar resultados por huella. Si no hay coincidencia fiable, pedir investigación sin inventar capítulo.

Para WEBTOON, tras context.py scan, ejecutar una vez `uv run python -m narracut.visual.library work/raw`. Se guardan los enlaces de las imágenes públicas de los capítulos candidatos. Para una ventana concreta usar `uv run python -m narracut.visual.library work/raw --episode 30 --start -8`. El índice empieza en 1 y admite desplazamientos desde el final. El índice y las imágenes consultadas quedan en caché. Los fragmentos del lector pueden partir una viñeta. Falta reconstruirla, detectar márgenes y globos, hacer OCR y buscar escenas por significado. No distribuir las imágenes de referencia como si fueran material original.

## 2. Validar voz y cortes

Revisar el crudo y después el montaje entero por separado. Medir pausas entre fonemas, respiraciones y frases según el estilo y auditar cada unión. Verificar orden, omisiones, nombres, variantes y chistes. Probar a ciegas con otro narrador u obra. Automatizar el bloqueo por huecos de revisión, discrepancias sin resolver y cambios de versión. Conservar historial de los tiempos en origen y salida, incluso si hay reordenación.

## 3. Preparar la entrega de voz

Conservar versión sin procesar y WAV de trabajo para el editor a 48 kHz, 24 bits. Probar −18 LUFS integrados y techo de −2 dBTP como punto inicial para una pista de voz con música y efectos posteriores. Medir de nuevo al exportar. voice.py ajusta ganancia y verifica el pico. El control de dinámica adaptable de grabaciones crudas aún requiere validación. Evitar recomprimir una voz ya limitada. Una ganancia más baja no repara distorsión previa.

## 4. Preparar la secuencia visual

Localizar la edición y traducción correctas. Vincular cada frase al capítulo, viñeta y región de origen. Proponer planos, mantener continuidad y permitir volver a una reacción previa. Separar imagen, fondo, voz y marcadores. Exportar recortes, hoja de tiempos, proyecto intercambiable y video de referencia. El editor remata animaciones, efectos y música. Confirmar antes de publicar que se dispone de derechos sobre el material.

El piloto Zombie cajas usa capturas del resultado publicado. Los bordes se ajustaron a esta muestra. Dos planos inclinados conservan el fondo integrado. La línea de tiempo FCPXML contiene rutas locales absolutas. La importación en el editor queda por probar. No sustituye la validación futura desde viñetas originales.

## 5. Proyectos de Audacity

Cuando el AUP4 termine de descargarse, trabajar sobre una copia íntegra. Conservar pistas, desplazamientos, versiones, silencios intencionales y solapamientos. Contrastar una exportación con la mezcla de Audacity antes de habilitar el flujo con varias fuentes.

## Evidencia de Zombie cajas

El MP3 de 1:47:18 entra en [Bene Y Yami](https://www.youtube.com/watch?v=vbtVU7BFvv0&t=7743s) a 2:09:03. La descripción identifica la obra como Renacimiento en el apocalipsis, alcanzando la cima abriendo cajas. No hay capítulo exacto verificado para este fragmento.

reports/zombie.csv contiene 24 consultas de 8 s, con similitudes de fuerza desigual. reports/sync.csv agrupa ventanas de 1 s según su desplazamiento, con 6251 s de apoyo en 6438 s enteros. Se observan 39 incrementos de desfase, por un total de 55,64 s. Los límites son aproximados. No añadir esas duraciones al WAV automáticamente. Verificar las transiciones de video por separado.

Reproducir el análisis con los archivos locales

```sh
uv run python -m narracut.visual.match_video "data/training/zombie cajas.mp3" work/video/channel.m4a > reports/zombie.csv
uv run python -m narracut.visual.sync_map "data/training/zombie cajas.mp3" work/video/channel.m4a reports/zombie.csv reports/sync.csv
uv run python -m narracut.audio.voice work/video/voice40.wav work/zombie/voice-v2.wav
uv run python -m narracut.visual.storyboard work/video/visual.mp4 work/zombie/voice-v2.wav work/zombie/layers-v2
```

El piloto usa los primeros 40 segundos del MP3 y 02:09:03–02:09:43 del video a 25 fps. En work/zombie, comparison.mp4 combina video publicado con la voz aislada. base.mp4 recompone planos estáticos y fondos. Los tiempos de shots.csv son fotogramas con fin exclusivo.
