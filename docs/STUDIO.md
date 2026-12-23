# Sona

La app de escritorio usa React, componentes shadcn/ui, Tailwind y Qt WebEngine con un motor de audio local. La interfaz compilada está incluida. Usa uv para instalar las dependencias del primer inicio. En macOS abre Sona.app desde la carpeta del proyecto. En Windows x64 extrae el ZIP y abre Sona.cmd.

## Conectar Astra

En cada inicio, Sona busca Codex y comprueba la sesión de ChatGPT, el catálogo de modelos y la creación de una conversación temporal con el modelo seleccionado. No envía un mensaje de prueba ni abre un proyecto para hacerlo. ChatGPT es opcional: **Continuar sin ChatGPT** entra a Sona sin sesión y lo recuerda. Abrir, editar y exportar funcionan igual; el chat y la revisión de Astra muestran **Conectar ChatGPT** cuando los usas. La comprobación ocupa toda la ventana y desaparece automáticamente cuando la conexión está lista. Si falla, vuelve a intentarlo o cierra la aplicación.

Al abrir, Sona se prepara sola. Si no encuentra Codex, lo instala. Si el Codex que encuentra no tiene sesión, prueba las otras carpetas de Codex del equipo (`CODEX_HOME`, `~/.codex`, `~/.config/codex` y, en Windows, `%APPDATA%\codex` y `%LOCALAPPDATA%\codex`) y usa la primera con una sesión de ChatGPT. Si no hay ninguna, o la sesión caducó o fue revocada, ofrece Conectar ChatGPT sin impedir el resto.  el paquete oficial de OpenAI para el equipo desde npm, verifica su huella SHA-512 y lo instala para Sona en la carpeta del usuario. Si falta una sesión, **Conectar ChatGPT** abre el navegador del sistema. Codex recibe la autorización y gestiona las credenciales. La disponibilidad del modelo y los límites dependen de tu cuenta.

Escribe directamente en el campo central de **Proyectos**. El selector de modelo está debajo del mensaje. Para trabajar con archivos locales, usa **Importar audio** o **Abrir proyecto** debajo del campo. Para buscar proyectos pulsa **Proyectos** o ⌘/Ctrl+K. Intro envía el mensaje y Mayús+Intro agrega otra línea. El cuadrado detiene la respuesta. Pulsa el nombre del modelo para cambiar el razonamiento o actualizar el catálogo de Codex. Sona muestra modelos visibles que admiten entrada de texto y audio. Si Astra solo admite texto, permite usarlo en el chat. Cambiar de modelo abre una conversación nueva. Cambiar el razonamiento conserva la conversación.

Sona recuerda el modelo y el esfuerzo en ~/.narracut/studio/model.json. Se aplican al chat y a nuevas revisiones por ChatGPT. Los resultados guardados se conservan. La opción API / proxy mantiene su propia configuración de GPT-6.3 Astra con esfuerzo bajo.

## Preparar medios desde el chat

Prueba «Busca capítulo 3 en Descargas y prepara el proyecto», «Extrae las pistas de entrevista.aup4» o «Descarga este ZIP y normaliza cada pista», seguido de un enlace HTTPS público directo. Sona busca hasta 30 coincidencias por nombre en carpetas accesibles y discos montados. Puedes indicar una carpeta concreta. Las páginas con inicio de sesión y los enlaces de reproducción requieren descargar primero el archivo.

Pulsa **Preparar** en una coincidencia para importarla localmente. El cuadrado detiene la tarea y elimina la importación incompleta. Sona conserva el original en una carpeta nueva dentro de `~/Music/Sona`, junto con un proyecto por fuente o pista. Pulsa **Abrir** para editar o el icono de carpeta para localizar los archivos. Los proyectos aparecen en Recientes. La copia de trabajo usa FLAC cuando corresponde y conserva fuentes de alta precisión. Solo si lo pides se normaliza cada pista a −1 dBFS de pico de muestra.

También puedes arrastrar un ZIP sin contraseña de hasta 100 medios, un vídeo, M4A o un proyecto SQLite de Audacity AUP3/AUP4 guardado y cerrado. Se extrae el primer flujo de audio de cada vídeo. Para clips superpuestos, efectos, formatos antiguos AUP o proyectos incompatibles, exporta WAV desde Audacity.

El chat recibe tu mensaje, incluidos los enlaces que pegues, y metadatos de las herramientas como nombres, carpeta inmediata, tamaños y duración. La búsqueda y preparación no envían el audio al modelo. Sona conserva la conversación en memoria mientras cambias de proyecto. Pulsa **Borrar conversación temporal** para vaciarla y volver al inicio. Al salir de Sona se descarta el chat.

## Abrir y guardar

Arrastra una grabación o usa Importar audio. Se admiten WAV, MP3, FLAC y AIFF mono o estéreo. El archivo se lee localmente. Para conservar los cortes de Narracut abre la carpeta del montaje desde el menú del nombre del proyecto. La aplicación se inicia en Proyectos sin cargar audio. Usa Cmd/Ctrl+K para buscar proyectos y acciones. En Revisiones, la lupa busca fragmentos y las tijeras buscan descartes. En esas búsquedas puedes filtrar por texto o tiempo. Usa las flechas y pulsa Intro. Esc cierra la búsqueda. La X quita una entrada sin borrar el archivo. Pulsa el icono de inicio en el editor para volver a Proyectos. En Apariencia, Sistema sigue los cambios del equipo en tiempo real y es la opción predeterminada. Claro y Oscuro se mantienen hasta que elijas otra opción. Puedes cambiarla al pie de Proyectos, en Opciones o en el menú del proyecto.

Los cortes se guardan automáticamente junto al audio o montaje. El icono de guardar o Cmd/Ctrl+S guarda el proyecto en su sitio, confirmando el estado actual en disco; solo si el proyecto aún no tiene un `.ncut` pide dónde crearlo, y esa misma acción guardada es la que continúa usando Ctrl+S desde entonces. «Guardar proyecto como…» en el menú del nombre crea una copia `.ncut` nueva y continúa en ella. El proyecto guarda las decisiones y las rutas. Conserva la fuente original y la carpeta de montaje en su ubicación. El historial de deshacer dura una sesión. Los proyectos que usan la misma fuente y plan comparten preferencias de análisis, ejemplos y biblioteca de exportaciones locales.

## Revisar

- **Por revisar** contiene propuestas de cambio, dudas y discrepancias. Escucha A para el crudo y B para el montaje de la zona visible. Confirmar acepta el estado actual del montaje. Las sugerencias no aplican cortes.
- **Astra** reúne los avisos que el modelo considera resueltos. Reabrir los devuelve a revisión humana. Cmd/Ctrl+Z lo deshace. Si cambia el audio del aviso, Astra vuelve a escucharlo.
- **Listos** contiene tus confirmaciones. Puedes reabrirlas.
- **Cola** aparece si quedan fragmentos sin analizar o alguna consulta falla. Puedes reanudar desde el control de Astra.

La revisión automática está activada para Jungle Juice 04. En otros proyectos se activa desde Analizar con Astra. Una grabación nueva usa un detector local de similitud acústica para generar candidatos. El modelo escucha los avisos detectados, no la totalidad de las horas de narración. El detector puede omitir errores. Si no encuentra candidatos no envía audio y no repite la búsqueda al reabrir el proyecto.

Astra recibe el crudo y el montaje de cada aviso, con cuatro segundos de contexto por lado, en una copia MP3 mono de 16 kHz. Recibe hasta cinco etiquetas de correcciones similares. En Revisión automática elige ChatGPT si tu catálogo admite audio. Las escuchas usan conversaciones temporales independientes del chat y consumen los límites de tu cuenta. La opción API / proxy usa OPENAI_API_KEY o CLIProxy, solicita store=false y puede consumir saldo. Los proyectos activos conservan su vía de acceso hasta que la cambies. Al pausar se detienen nuevos envíos y se solicita interrumpir los turnos de Codex en curso. Los avisos interrumpidos quedan pendientes, no como fallos. Una respuesta mal formada solo hace fallar su aviso, que pasa a la Cola. La revisión se detiene ante un error permanente del proveedor, como la falta de saldo o un modelo sin audio, o tras tres avisos fallidos seguidos. Si cierras Sona durante las escuchas, no empieza otra tanda y la ventana se cierra al terminar las que están en curso. Escuchar con Astra consume cuota, así que nunca empieza solo: un proyecto nuevo tiene la revisión apagada, y uno que la tenía activada se abre en pausa hasta que pulses Reanudar análisis. Durante esa sesión sigue escuchando lo que cambie. Pausar análisis la detiene. Para apagarla en el proyecto usa Desactivar revisión automática en el diálogo de Astra. Los cambios que afectan al audio de un aviso pueden generar una nueva escucha. El botón de Astra permite desactivar la revisión.

Solo se apartan los resultados de mantener con certeza alta y sin duda explícita. Se comparan las cuatro prioridades con las escuchas A/B anteriores cuando coinciden sus ventanas. Una contradicción requiere evaluación humana. La certeza es una valoración del modelo y no una garantía. Los resultados se almacenan en ~/.narracut/studio/triage y, en un montaje compartido, también en `colaboracion/<nombre>.<equipo>.escuchas`, de donde los toman los demás equipos. Las decisiones humanas y los ejemplos acústicos se guardan por separado. Deshacer actualiza esos ejemplos. Los pesos de Astra no cambian.

## Cortes exactos y escucha comparada

Si el montaje tiene `palabras.json`, Astra recibe las palabras del crudo numeradas y señala qué palabras o qué hueco cortar. El aviso se escucha solo alrededor de esos cortes, con 1,5 s de contexto, y la onda los marca a rayas. Con un solo corte queda seleccionado para que X, R o los bordes actúen sobre él. Las tijeras de la fila y el botón Cortar quitan solo esos fragmentos y completan la revisión. En un aviso de más de 3 s sin cortes exactos no hay tijeras.

Con la revisión automática activada, Sona aplica sola una propuesta de cortar con certeza alta, sin duda y cortes de hasta 2,5 s, una vez por aviso. Luego Astra escucha el resultado. Si suena bien, el aviso pasa a Astra como «Cortado por Astra», con el corte marcado con línea discontinua. Si no, vuelve a una persona con el corte ya hecho. Reabrir o deshacer lo devuelve a revisión. Estos cortes no cuentan como decisiones humanas.

Si Astra pide recuperar, señala las palabras exactas que faltan, marcadas a rayas verdes, y el botón de la fila las recupera. El botón del altavoz de la cabecera elige la salida de audio. Sona la recuerda por nombre y, si se desconecta, usa la predeterminada del sistema. Si cambias de salida mientras suena, sigue en el mismo punto por la nueva. A y B cambian entre crudo y montaje en el mismo punto mientras suena. A→B viene desactivado. Si lo activas (V), al abrir una revisión se oye el crudo y después el montaje del mismo pasaje; Sona recuerda tu elección.

## Colaborar

El botón de personas de la cabecera activa la colaboración en un montaje con carpeta. Cada persona escribe solo su archivo `colaboracion/<nombre>.jsonl`, así que iCloud Drive, Dropbox, Syncthing o una unidad de red nunca ven dos escrituras sobre el mismo archivo. Comparte la carpeta del montaje completa. Cada persona necesita su copia del crudo con la misma huella, y Sona recuerda su ruta en `colaboracion/<nombre>.studio.json`.

Sona lee los registros cada segundo, más o menos, y repite todos los cambios en el mismo orden, de modo que todos ven el mismo montaje. Al llegar un cambio ajeno muestra quién lo hizo. Cmd/Ctrl+Z deshace tu último cambio sin tocar los de los demás. En el historial puedes deshacer cualquier cambio o volver al montaje tal como quedó tras uno. Las dos acciones añaden un cambio nuevo y nunca borran nada, así que también se pueden deshacer. Si dos personas editan el mismo audio sin haber visto el cambio de la otra, queda el último y el historial lo marca como simultáneo. Lo que Astra ya escuchó en un equipo no se vuelve a pedir en otro, pero si dos personas activan la revisión automática a la vez pueden escuchar el mismo aviso nuevo antes de verse: conviene que la active solo una.

Cada corte termina con su línea ya escrita y confirmada en disco (`fsync`) en tu `<nombre>.jsonl`: ese archivo es el punto de control. `<nombre>.studio.json` es solo tu vista local y se reconstruye repitiendo los registros, así que si un equipo pierde ese archivo no pierde nada.

Mientras colaboras, Sona publica dónde estás escuchando en tu `<nombre>.presence.json` y la onda dibuja la línea de cada compañero en su color, con su nombre; si está reproduciendo, la línea se mueve con él. Si la línea queda fuera de lo que ves, aparece en el borde de ese lado con su avatar, su nombre y su tiempo, y un clic te lleva allí. La barra de vista general muestra siempre a cada compañero con su avatar, en toda la obra. Al salir del proyecto la línea se borra.

El crudo se reparte en partes iguales entre las personas, nunca el montaje, así que editar no mueve ningún límite. El reparto acordado vive en `colaboracion/reparto.json`, igual en todos los equipos: `{"start": frame, "people": ["brahiam", "Mark"]}`. Desde `start` hasta el final, la primera porción es de la primera persona, la segunda de la segunda, y así. Escuchar, confirmar o abrir otro equipo no lo cambia; solo editar ese archivo. Si no existe, se reparte todo el crudo entre los revisores humanos en el orden de su primer cambio. Astra no cuenta: solo procesa audio. La onda sombrea cada parte con su dueño y tu parte se marca como tuya. Es una guía, no un bloqueo.

La identidad es tu nombre de colaboración, no el equipo ni la red, y no distingue mayúsculas: `Brahiam` y `brahiam` son la misma persona. Tu avatar y tu nombre aparecen al pie del panel de proyectos. Si no guardaste uno, Sona usa el nombre de tu cuenta del sistema. Si continúas en otro equipo, guarda el mismo nombre en ambos; si no, aparecerías como otra persona, aunque sin parte propia porque `reparto.json` fija las personas. La presencia sí es por equipo (`<nombre>.<equipo>.presence.json`), para que veas dónde lo dejaste en el otro. Deja que la carpeta termine de sincronizarse antes de seguir editando desde el otro equipo.

### Actualizaciones

La app instalada busca una versión nueva al abrir, en el servidor de colaboración. Usa el código de cualquier montaje compartido de ese equipo, o el que se dio al instalar. Si hay una versión nueva, la descarga en segundo plano, comprueba su huella y la instala al cerrar Sona; **Reiniciar ahora** la instala en ese momento. Codex se mantiene al día solo: si el que encuentra es más viejo que el que Sona trae fijado, instala esa versión para Sona. La sesión de ChatGPT se conserva, porque vive en la carpeta de Codex.

### Cerrar el montaje sin revisión

En el diálogo de Astra, **Cerrar el montaje sin revisión** hace lo mismo que `finalize`, sin comandos. Astra lee y escucha la grabación entera, corta tomas fallidas y habla ajena, vuelve a oír el montaje terminado y comprueba cada empalme nuevo. En la cola quedan solo sus dudas, con el nombre «Duda», para quien quiera oírlas. Lo que una persona editó o confirmó no se toca, y se puede seguir editando mientras trabaja. Consume bastante cuota de audio: si se agota, guarda lo escuchado y continúa al pulsar otra vez. Puedes elegir que escuche Gemini en lugar de Astra. Si el proyecto no era compartido, Sona activa antes la colaboración con tu nombre, para que los cortes lleguen en vivo. Los resultados medidos están en [LEARNING.md](LEARNING.md#09--leer-y-escuchar-la-grabación-completa).

### Sincronizar por internet

Sin carpeta compartida, Sona sincroniza el montaje a través de un servidor propio (`narracut/studio/relay.py`, desplegado en `sona.brahiam.com` como el contenedor `sona-relay`). Solo viajan los registros de cada persona, las líneas de escucha, el reparto y los archivos que definen el proyecto (`pendientes.csv`, `palabras.json`, `draft/plan.json`); el audio nunca sale del equipo, así que cada persona necesita su copia del crudo. Mientras el proyecto está abierto, Sona intercambia cada 3 s: sube lo suyo y baja lo de los demás. Un registro solo crece, el servidor rechaza cualquier copia que no lo extienda y dos copias distintas se informan sin tocar ninguna. El equipo que preparó el montaje es el anfitrión y publica los archivos del proyecto; si cambian (por ejemplo cuando `finalize` añade avisos de trama), los demás los bajan y Sona reabre el proyecto sola.

Lo que Astra ya escuchó también viaja: cada equipo anota sus veredictos en `colaboracion/<nombre>.<equipo>.escuchas`, que solo crece, y Sona copia los de los demás a su caché antes de pedir nada, así que un aviso con el mismo audio nunca se paga dos veces. Los archivos que solo crecen se suben por partes: el servidor recibe únicamente lo añadido desde la última vez.

El servidor es el punto central: cada equipo se sincroniza con él, no con los otros, así que no hace falta que estén encendidos a la vez. `finalize` también se sincroniza por su cuenta cada 15 s mientras trabaja y al terminar, y publica la cola si la revisión de trama la cambió, así que no hace falta tener Sona abierta en el equipo donde corre.

Para unirse basta el código y una copia del audio original. En el panel de proyectos, **Unirse con código** pide tu nombre, el código y una carpeta, baja el proyecto entero (cola, plan, palabras, registros, veredictos y `draft/raw.json` sin la ruta del anfitrión) y te pide localizar el audio, del que comprueba la huella. La nube de la cabecera muestra si Sona está al día, si sube o baja cambios, o si no puede sincronizar. El servidor guarda solo texto, unos pocos MB por proyecto, y nunca audio.

Cada exportación deja una foto del montaje final en `entrenamiento/`, que también se reúne en el servidor, para seguir entrenando el modelo de cortes con lo que cada uno terminó (ver `docs/LEARNING.md`).

Cada equipo guarda la dirección y la clave en `sincronizar.json`, en la raíz del montaje, que nunca se sincroniza. En Colaboración, **Copiar código** da la invitación (`https://sona.brahiam.com#clave`); la otra persona abre su copia del montaje, escribe su nombre, pega el código y pulsa **Unirse**. Para un proyecto nuevo, crea su espacio con `ssh server 'docker exec sona-relay python /app/relay.py create'` y escribe la configuración del anfitrión con `sync.write_config(carpeta, "https://sona.brahiam.com", clave, True)`.

### Preparar otro equipo (o darle las instrucciones a su agente)

Lo más corto es `uv run python -m narracut.studio.join "<código>" --aup4 original.aup4 --nombre Mark` (o `--raw input.wav`). Ese comando extrae el crudo, baja el montaje, comprueba la huella, guarda el nombre y el canal de actualizaciones, y abre el proyecto una vez para verificarlo. [AGENTS.md](../AGENTS.md) describe la preparación completa para que el agente de quien clona el repositorio la haga solo. Paso a paso:

La carpeta del montaje conserva el mismo nombre en todos los equipos y se comparte entera; la ruta completa puede diferir. La identidad del proyecto no depende de la ruta ni del nombre de la carpeta, sino de la huella del crudo, el plan y la cola, así que dos copias con el mismo contenido son el mismo proyecto.

1. Instala Sona desde *Releases* (o clona el repositorio y ejecuta `uv sync --locked --extra studio` con Python 3.12 y FFmpeg).
2. Sincroniza la carpeta del montaje completa, incluida `colaboracion/` con sus `<nombre>.jsonl`. No edites esos archivos a mano.
3. Copia el crudo exacto o extráelo del mismo `.aup4` con `uv run python -m narracut.audio.audacity original.aup4 carpeta` (da el mismo `input.wav`, byte a byte). Si `draft/raw.json` apunta a una ruta que no existe ahí, Sona pide localizarlo al abrir y comprueba que la huella (`source_sha256`) coincida.
4. Abre el montaje, pulsa el botón de personas y escribe tu nombre. Escribe el nombre que figura en `reparto.json` (por ejemplo `Mark`), propio y único: firma tu `<nombre>.jsonl`, tu vista `<nombre>.studio.json` y tu línea de escucha. Un agente puede fijarlo sin interfaz con `uv run python -c "from narracut.studio.collab import save_name; save_name('Tu nombre')"`, que lo guarda en `~/.narracut/studio/autor.json` de ese equipo.
5. Haz un corte cualquiera y comprueba que aparece tu `colaboracion/<tu nombre>.jsonl` y que al compañero le llega en segundos. A partir de ahí todo corte de cada uno se reconstruye en los demás desde los registros.

## Editar y exportar

F11 en Windows o ⌃⌘F en Mac (también el botón verde, o Pantalla completa en el menú del proyecto) pone Sona a pantalla completa.

Pulsa una fila de Revisiones para escucharla desde su marca de inicio hasta el final indicado con el zoom actual. Si la vista abarca más de ocho segundos y sobra espacio alrededor de la revisión, Sona acerca la onda con un segundo de contexto a cada lado. El subrayado violeta en la onda y la línea del mismo color en la fila identifican la revisión activa. Otro clic pausa la escucha. Si el fragmento ya está descartado, oirás el crudo. Las banderas de la miniatura encuadran la zona sin iniciar la reproducción.

En la fila activa, la marca verde confirma el montaje actual. Las tijeras cortan el intervalo y completan la revisión en un solo paso. Cmd/Ctrl+Z deshace ambas acciones. Si solo hay una marca puntual, delimita el corte en la onda antes de confirmar. Reabrir devuelve la revisión a la cola sin cambiar el montaje.

Si la prioridad solo tiene una marca de inicio, se escuchan hasta cuatro segundos desde esa marca. El subrayado indica la escucha y no crea una selección de corte. Arrastra en la onda para delimitar otro intervalo. Cada proyecto se abre en Montaje con la reproducción continua activada. L activa el bucle y C alterna la reproducción continua hasta el fin de la obra. La reproducción continua sigue activa al pausar, al hacer clic o al elegir otra revisión, hasta que la desactives. Los botones de repetición e infinito se encuentran junto al reproductor. Elegir otra revisión desactiva el bucle.

Pulsa las tijeras junto a Revisiones para buscar cualquier descarte, incluso los que son demasiado pequeños para distinguirse en la onda. Un clic en la onda solo coloca el cursor, sin reproducir. Espacio reproduce desde ahí: en audio conservado hasta el próximo corte o el borde visible, y en un descarte la parte visible del crudo. A reproduce el crudo y B permite escuchar el empalme con hasta un segundo de contexto a cada lado cuando la selección está descartada.

Arrastra cualquiera de los bordes ámbar para ampliar o acortar un descarte. Esc cancela el arrastre. Soltarlo guarda un solo cambio. Al modificar un corte original, Sona conserva ejemplos locales del lado corregido y la duración para orientar escuchas similares. Deshacer también actualiza estos ejemplos. Si antes colocaste el cursor en el punto del error, ese punto es magnético durante el arrastre: al acercarte (unos 12 píxeles) el borde se pega a él y el corte llega justo hasta ahí; si sigues arrastrando más allá, el borde queda libre y corta —o recupera— todo lo que cruce, incluidos otros cortes, en el mismo cambio. Sabemos lo que hacemos, y deshacer revierte el arrastre entero.

En cada revisión con resultado, Astra indica su criterio. Si recomienda cortar o recuperar y el intervalo completo es compatible con el montaje y está visible, el botón de acción aplica esa acción y completa la revisión. Mantener confirma el estado actual. En marcas puntuales o ambiguas, delimita el audio manualmente. Cambiar el montaje solo invalida escuchas afectadas.

Pulsa el tiempo de la izquierda o **G** para ir a un tiempo: se abre con un campo por unidad —horas, minutos, segundos y milisegundos— ya rellenos con la posición actual, así que basta cambiar la unidad que quieras y pulsar Intro. Al reabrir un proyecto, el cursor vuelve al punto donde la escucha se detuvo la última vez. La vista abre en **Listos** —los fragmentos ya confirmados o resueltos, para escucharlos en secuencia— y con el panel de revisiones contraído; el botón de panel de la cabecera lo despliega cuando haga falta volver a *Por revisar*.

Espacio reproduce y pausa. Desliza dos dedos de lado a lado para recorrer la pista o arriba y abajo para ajustar el zoom alrededor del puntero. Pellizcar con dos dedos amplía más rápido. Con ratón, usa la rueda para ampliar y Mayús + rueda para desplazarte. Usa F para ver toda la obra, doble clic para centrar ocho segundos, Z para ampliar la selección y la miniatura para desplazarte. Las banderas saltan a las prioridades. Los iconos de panel pliegan los proyectos a la izquierda y las revisiones a la derecha. Pulsa el criterio de Astra para plegar su explicación.

Arrastra en la onda para seleccionar. X corta y R restaura. Pulsa + en la franja ámbar para recuperar un intervalo completo o − para volver a cortarlo. Los corchetes recorren los cortes. El control de ajustes permite indicar muestras exactas. Cmd/Ctrl+Z deshace y Cmd/Ctrl+Mayús+Z rehace.

Exportar muestra el reproductor del montaje sin masterización y permite guardar la obra o la selección como MP3 ligero, WAV o FLAC de 24 bits. Exportaciones reproduce los archivos escritos, permite desplazarse por ellos y abrir sus carpetas. Los archivos existentes no se sobrescriben. Los archivos de entregas anteriores pueden incluir otra masterización.

## Desarrollo

Desde la raíz ejecuta la aplicación con `uv run --locked --extra studio python -m narracut.studio.desktop`. La versión Qt anterior sigue disponible con `python -m narracut.studio` en el mismo entorno. Para reconstruir la interfaz ejecuta `npm ci` y `npm run build` dentro de studio-ui. No hace falta iniciar un servidor.


En macOS los botones de ventana se integran en la interfaz. Arrastra desde una zona libre del encabezado. El zoom solo modifica la onda. Una nueva ejecución de Sona cierra la instancia anterior cuando no está abriendo, analizando o exportando un proyecto. Los cambios guardados se conservan. El historial de deshacer termina con la sesión.


## Actividad

El botón de actividad de la cabecera muestra la verificación de la fuente, la carga de decisiones, la onda, el análisis acústico, la revisión y la exportación. El panel se abre al prolongarse una tarea. Puedes cerrarlo y seguir trabajando. Cada barra refleja el avance de su propia etapa. Una barra móvil sin porcentaje indica que todavía no hay una medida de avance. La cuenta de Astra corresponde a los fragmentos pendientes al iniciar ese lote. Pausar la revisión deja intactas las tareas externas.

Sona también muestra procesos locales de este repositorio en ejecución para la misma grabación. Incluye Whisper, transcripción literal y por frases, codificación de voz, extracción de características, predicción de edición, verificación, empalmes, prosodia, reinicios, contexto y protección de cortes. Se ejecutan por separado. Abrir el editor no lanza esos modelos ni instala sus dependencias. Para procesos que solo reciben el directorio del codificador, la asociación usa la huella del montaje o la registrada al ejecutar el codificador.

Los procesos escriben estados locales en ~/.narracut/studio/activity sin audio ni transcripciones. Tras dos minutos sin actualizaciones, el panel indica «Sin señal». Las tareas terminadas se muestran durante la sesión del proyecto.


## Onda nativa

Para ventanas de hasta 16 segundos, el editor usa una biblioteca Rust para calcular los picos de la señal. Incluye binarios para Mac con Apple Silicon y Windows x64. Si la biblioteca no se puede cargar, Sona utiliza NumPy. Para recompilar desde macOS arm64 con Rust y el destino x86_64-pc-windows-gnu, ejecuta `sh narracut/studio/native/build.sh`.


## Respiraciones

Conserva las respiraciones muy sutiles. Si una toma de aire breve y aislada distrae entre frases, selecciona solo el aire y pulsa **H** o el botón de viento. Sona reduce el nivel 24 dB con transiciones de 15 ms y conserva la duración de la pausa. A y B permiten comparar crudo y montaje. Para revertir el ajuste, pulsa la marca azul inferior del intervalo o coloca el cursor dentro y pulsa H. También se puede deshacer.

Referencia editorial de Jungle Juice 04 en el crudo, 01:05:55.315–01:05:55.525, entre «mitad» y «Lo». Las revisiones nuevas de Astra reciben este criterio. La atenuación se aplica por selección, sin procesar indiscriminadamente todas las pausas.

## Cabecera de macOS y zoom

Abre Sona.app o Sona.command para usar el ejecutable nativo enlazado con el SDK 27.2. El lanzador obtiene la biblioteca de Python del entorno de uv y la carga dentro del mismo proceso. AppKit administra los controles de ventana. El aspecto puede variar al iniciar el módulo directamente con un Python enlazado con un SDK anterior. Para recompilar en Mac usa `sh narracut/studio/native/build-launcher.sh` con las herramientas de desarrollo y el SDK 27 de macOS instalados.

La línea de tiempo reserva muestras a ambos lados de la vista. Durante el zoom, la onda, la regla y las marcas se dibujan con las mismas coordenadas de origen mientras se actualiza la resolución.
