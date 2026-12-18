---
name: narracut
description: Editar o auditar narración larga en WAV PCM16 con escucha nativa, decisiones de toma trazables y montaje local en el proyecto NarraCut.
---

Desde la raíz del proyecto usa `uv run python -m narracut`. Para iniciar, añade `init work/ID FUENTE.wav` con un directorio nuevo. Para reanudar, usa `status work/ID`. El WAV original es inmutable.

## Audacity

Si recibes AUP4 cerrado y guardado, trabaja en una copia completa con la misma huella. Ejecuta `uv run python -m narracut.audio.audacity COPIA.aup4 work/EXTRACCION`. Conserva original.wav flotante y project.json con los bloques y recortes. Inicializa una sesión nueva con input.wav. Ante efectos, varias pistas independientes, otra frecuencia o recuperación pendiente usa Audacity y verifica su mezcla. No concatenes sampleblocks por identificador.

## Contexto de la obra

Si se necesita transcripción fiel en español o la API está bloqueada, sigue la sección de transcripción literal de docs/AUDIO.md. Usa `python -m narracut.asr.literal` con Cohere en modo verbatim y --job para la fuente de la sesión. Usa el settings.json resultante como --model en `python -m narracut.asr.context` y `python -m narracut.review.preflight`. Ejecuta `python -m narracut.asr.check_gaps` y contrasta los reintentos con la onda y la escucha. Las dos lecturas pueden omitir palabras. Para subtítulos de vídeo transcribe el WAV montado. No transfieras los tiempos del crudo al máster. La transcripción nunca autoriza marcar reviewed.

Para un índice local de Whisper ejecuta `uv run python -m narracut.asr.transcribe work/ID --full` y luego `uv run python -m narracut.asr.context scan work/ID`. Comprueba indexed frente a total. Los segmentos ASR se solapan y pueden inventar palabras. Su tiempo es orientativo. Consulta otras menciones con `uv run python -m narracut.asr.context find work/ID "nombre" "variante"`.

Si falta perfil, deduce títulos candidatos escuchando inicio, centro y cierre. Distingue manhwa, anime, adaptación y referencias humorísticas a otras series. Para anime usa `uv run python -m narracut.asr.context shows "Título"`, verifica año y formato, y consulta `uv run python -m narracut.asr.context episodes ID "personaje" "evento en inglés"`. Solo el título y el ID salen a TVmaze. Verifica con una fuente oficial y dos pistas independientes de la misma escena. Para manhwa contrasta con el capítulo del editor. Crea perfiles locales siguiendo references/jungle-juice.json y vuelve a ejecutar scan. No extrapoles un capítulo a los huecos ni fuerces una sola obra si se trata de una recopilación.

Contrasta cada duda con el audio antes y después, tomas alternativas, guion si lo hay y contexto documentado. Conserva apodos deliberados y apartes. Si solo falla ASR, corrige la anotación. Si existe una toma mejor, justifica la elección en notes con enlace y tiempos. Si el error es audible y falta toma válida, añade la duda a la lista unresolved del bloque y deja reviewed en false. No inventes una locución. El render queda bloqueado hasta resolverla.

## Montaje

1. Lee docs/AUDIO.md. Prepara copias ligeras con `uv run python -m narracut.review.packets FUENTE.wav work/packets`. Usa el manifiesto de la fuente correcta. Un solo MP3 por solicitud independiente, sin adjuntar el historial de audio. Si la conversación acumula audio usa el flujo de solicitudes independientes de `python -m narracut.review.listen` con autorización para la API. Guarda el resultado local antes del siguiente envío. Ante exceso de duración subdivide, ante facturación inactiva detén los envíos y conserva el progreso. Si solo se obtiene texto o una ruta deja pendiente la escucha. Verifica el original si difieren los canales o tienes dudas.
2. Escucha cada bloque completo. Cada bloque de 45 s se divide en núcleos de hasta 23 s con hasta 2 s extra a cada lado. Convierte el tiempo local a frames originales con origin + round(segundos × rate). Confirma límites finos en la onda original. Compara intentos completos, incluso en bloques distantes. Conserva la intención, humor, nombres y repeticiones enfáticas. No presupongas que siempre gana el último intento. Ante duda amplía contexto y registra el conflicto.
3. Edita review.json. En cada núcleo escribe notes con lo oído y cuts con elementos [inicio, fin_exclusivo, motivo] en frames absolutos, ordenados sin solapes. El núcleo que contiene el inicio es dueño del corte. Para reordenar, deja todos los cuts vacíos y define sequence en la raíz con la misma estructura, ahora enumerando TODO lo que se conserva en orden de salida. Audita omisiones y duplicados. Marca reviewed solo tras escuchar y resolver el núcleo.
4. Ejecuta `render work/ID`. Revisa en estéreo cada unión de joins.json (frames del resultado) y escucha todo edit.wav en una segunda tarea de revisión con init y clip. Contrasta con las tomas descartadas. Si corriges, usa otra carpeta con el manifiesto corregido y vuelve a revisar la versión resultante. El programa comprueba cobertura declarada, no puede certificar la escucha. Informa pendientes y distingue montaje de máster. Nunca uses el limpio como fuente de un ensayo a ciegas.

## Referencias visuales y entrega

Si la obra tiene capítulos candidatos públicos de WEBTOON ejecuta `uv run python -m narracut.visual.library work/ID`. Consulta library.json y solicita una hoja puntual con `uv run python -m narracut.visual.library work/ID --episode N --start P --count 8`. Consulta las imágenes en caché antes de repetir búsquedas. No asumas que los límites de archivo corresponden a viñetas. Mantén los tiempos de la voz separados de los del montaje visual. Revisa docs/ROADMAP.md para criterios de audio, límites del piloto y entregables.

## Fuentes múltiples y recortes

Consulta docs/VISUAL.md y reports/sources.json. Busca primero el diálogo con `python -m narracut.visual.find_panel`. Si falta, usa `python -m narracut.visual.sources` con alias y el capítulo. Si la ficha es insuficiente usa las consultas fallback con búsqueda web y comprueba personajes y eventos. Prioriza `python -m narracut.visual.acquire` panels para WEBTOON, Tapas o MangaDex y `python -m narracut.visual.scenes` para fragmentos locales consecutivos. Conserva los PNG originales y abre review.jpg para seleccionar. Revisa visualmente el texto y amplía las ventanas truncadas. Usa `python -m narracut.visual.refine` para bordes diagonales claros. Ninguna coincidencia de título u OCR aprueba un recorte automáticamente.

## Pistas y entrega de voz

Con o sin transcripción ejecuta `uv run python -m narracut.review.preflight work/ID`. Usa listening_cues de clip para comparar puntos distantes. Los segundos son absolutos y aproximados. Escucha todo aunque no haya avisos. Una frase repetida al volver de un comentario y una vacilación cómica pueden ser intencionales. Ante una falsa salida corta, la transcripción puede omitirla por completo.

Después del montaje aprobado ejecuta `uv run python -m narracut.audio.master work/ID/edit.wav work/ID/voice.wav` para voz a 48 kHz. Usa --no-compression cuando la fuente ya esté comprimida. Comprueba voice.json, escucha todo el máster y registra las dudas antes de entregar. Genera los tiempos con `uv run python -m narracut.audio.edit_map work/ID`. En extractos usa --origin para referirlos al crudo padre.

## Revisión local y carpeta de entrega

En revisiones asistidas usa la sección «Segunda revisión sin red» de docs/AUDIO.md para completar los huecos de montaje y máster sin enviar audio. Comprueba también repeticiones cortas de artículos y preposiciones, incluso si la transcripción solo muestra una palabra. Escucha el contexto y distingue una toma fallida de un cambio de voz deliberado. Repite la comprobación después de cada corrección. Los informes automáticos nunca autorizan marcar un bloque como revisado por una persona.

Para empaquetar una revisión con la transcripción del máster usa `uv run python -m narracut.audio.delivery work/ID work/ID/literal/HUELLA/transcript.json "deliveries/OBRA"`. Mantén la entrega completa fuera de Git. Comprueba SHA256SUMS desde su raíz y revisa los enlaces de medios del proyecto.

## Modelo de edición local

Para proponer cortes desde un crudo nuevo lee docs/LEARNING.md y ejecuta `work/asr-lab/env/bin/python -m narracut.learning FUENTE.wav work/learning/ID`. Con el segundo verificador instalado añade --verify. Usa verified/review.csv y omissions.csv para localizar desacuerdos, reinicios internos y huecos de alineación. En la primera pasada usa predictions/review.csv. Registra decisiones explícitas en review.csv desde el original. Comprueba las toses que ASR puede confundir con risas y conserva repeticiones intencionales. Deja en blanco los casos pendientes. El consenso aún puede eliminar contenido útil. Mantén las sesiones de prueba y sus extractos fuera del entrenamiento. No uses un borrador automático como etiqueta aprobada ni como entrega final.

## Prueba independiente con el crudo

Si el usuario pide editar sin ayuda del limpio, sigue «Montaje desde el crudo y evaluación separada» en docs/AUDIO.md. Aísla el WAV fuente y sus lecturas locales. Usa utterances para los reintentos cortos, raw_edit para el borrador y restarts en el máster para detectar frases repetidas. Escucha los descartes, las sílabas débiles y las indicaciones al editor. Conserva las bromas y énfasis intencionados. Registra las decisiones en muestras del original y genera otra versión desde el crudo. No uses ediciones anteriores guiadas por la referencia. Solo después de fijar el plan puedes ejecutar compare_edit para informar métricas agregadas. Verifica las huellas, los dos canales y la cobertura de local_qa. Usa delivery con --raw-only para una entrega de revisión. Distingue la inspección automática de una escucha humana completa.
