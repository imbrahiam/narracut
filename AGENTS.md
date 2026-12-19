# NarraCut: instrucciones para agentes

NarraCut sirve para editar narraciones largas en español. **Sona** es su app de escritorio: es la interfaz React de `studio-ui/`, compilada en `narracut/studio/ui` y abierta en PySide6. Para el flujo de edición desde la terminal consulta [.agents/skills/narracut/SKILL.md](.agents/skills/narracut/SKILL.md). Para la app y la colaboración consulta [docs/STUDIO.md](docs/STUDIO.md).

## Si te piden "prepara esto para colaborar en el montaje"

Es lo normal cuando alguien clona el repositorio para trabajar en un montaje compartido. Hazlo todo tú, sin pedirle pasos a la persona. Solo necesitas dos datos de ella: el **código de invitación** y su **nombre** del reparto (por ejemplo `Mark`). Si no te los dio, pídeselos. Quien la invitó le pasó el código por privado.

El código tiene la forma `https://sona.brahiam.com#clave` y es una credencial. No lo escribas en ningún archivo del repositorio ni en un commit, y no lo pegues en servicios externos.

1. **Herramientas.** Necesitas git y [uv](https://docs.astral.sh/uv/); uv descarga Python 3.12 por su cuenta.
   - Windows: `powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - Mac: `curl -LsSf https://astral.sh/uv/install.sh | sh`

   Luego, en la raíz del repositorio, ejecuta `uv sync --locked`. Con eso basta para preparar el montaje; Sona se instala aparte en el paso 2.
2. **Instala Sona.** No se ejecuta desde el código.
   - Windows: `powershell -ExecutionPolicy Bypass -File packaging/install-windows.ps1 -Code "<código>"`. El script baja Sona del servidor de colaboración, comprueba su huella, la instala en `%LOCALAPPDATA%\Programs\Sona`, crea los accesos directos y verifica que arranca. Desde entonces Sona se actualiza sola.
   - Mac (Apple Silicon): baja `Sona-macos-arm64.zip` de https://github.com/imbrahiam/narracut/releases/latest, descomprímelo, mueve `Sona.app` a `/Applications` y ejecuta `xattr -dr com.apple.quarantine /Applications/Sona.app`.
3. **Busca el proyecto de Audacity (`.aup4`).** La persona recibió el mismo `.aup4` que usa el anfitrión. Búscalo en sus carpetas habituales (Descargas, Documentos, Escritorio, discos externos) con un `find` o `Get-ChildItem -Recurse -Filter *.aup4`. Si hay varios o ninguno, pregúntale cuál es. El archivo debe estar cerrado en Audacity y guardado.
   - Si en lugar del `.aup4` tiene el WAV del crudo ya extraído, usa `--raw` en vez de `--aup4` en el paso 4.
   - La extracción ocupa lo mismo que el audio sin comprimir (unos 4,7 GB para 7 h), así que comprueba antes el espacio libre.
4. **Únete al montaje y compruébalo.** Ejecuta:

   ```sh
   uv run python -m narracut.studio.join "<código>" --aup4 "<ruta del .aup4>" --nombre "<nombre>"
   ```

   El comando hace lo siguiente:
   - Extrae `crudo/input.wav` del `.aup4`, idéntico byte a byte al del anfitrión.
   - Baja el montaje del servidor a `Documentos/Sona/<nombre del aup4>`. Usa `--carpeta` para elegir otra ruta.
   - Comprueba que la huella del crudo coincide con la del proyecto.
   - Guarda el nombre de la persona y el canal de actualizaciones.
   - Abre el proyecto una vez y muestra un resumen.

   Si sale bien, el resumen muestra la carpeta, la duración del crudo y del montaje, quién ha editado y el `reparto`. Comprueba que el nombre de la persona figura en ese reparto. Si figura con otra grafía, vuelve a ejecutar el comando con ese nombre exacto.
5. **Abre Sona con el montaje.**
   - Windows: `Start-Process "$env:LOCALAPPDATA\Programs\Sona\Sona.exe" -ArgumentList '"<carpeta>"'`
   - Mac: `open -a Sona --args "<carpeta>"`

   La nube de la cabecera indica si Sona está al día. Los cortes de cada persona llegan a las demás en segundos y la línea superior de la onda marca la parte de cada una. El marcador de esa línea indica dónde dejó su último corte.

Si un paso falla, lee el mensaje: todos explican la causa en una frase.
- **"la huella no coincide":** el `.aup4` o el WAV no es el del montaje.
- **"El servidor aún no tiene el proyecto":** el anfitrión debe abrirlo una vez en Sona.
- **Autoguardado pendiente o archivos `-wal`:** abre el `.aup4` en Audacity, recupéralo, guárdalo y ciérralo.

Iniciar sesión con ChatGPT en Sona es opcional. Las revisiones con modelos solo se lanzan a mano desde la app.

### Lo que no hace falta instalar

Para colaborar en un montaje ya procesado no hace falta ningún modelo. Esto vale en Windows, en Mac y en Mac Intel.
- **Qué basta:** Sona, `uv sync --locked` y el comando `join`.
- **Qué no instalar:** mlx, mlx-audio, mlx-vlm, Whisper, PyTorch, CUDA ni el entorno `work/asr-lab`. No los instales aunque veas referencias en `docs/` o en `narracut/learning`. Si un paso de la preparación parece pedirlos, te desviaste de esta guía.
- **Por qué no hacen falta:** el anfitrión ya pasó el modelo, que elige los cortes, marca las repeticiones y recorta las respiraciones. Su resultado viaja en los archivos del proyecto: `draft/plan.json`, `palabras.json` y `pendientes.csv`.

Procesar audios **nuevos** con el modelo sí necesita instalar algo más, y solo si te lo piden. Esto funciona en un Mac con Apple Silicon (mlx) y en Windows con una tarjeta NVIDIA (PyTorch con CUDA):

1. `uv sync --locked --extra model`
2. `uv run python -m narracut.learning.setup fetch` baja los codificadores públicos.
3. `uv run python -m narracut.learning.setup unpack pesos.zip` instala los modelos entrenados. Son privados: pídele a la persona el `pesos.zip`; no se descargan de ningún sitio.
4. `uv run python -m narracut.learning.setup check` comprueba que esté todo.

Los comandos para procesar están en [docs/LEARNING.md](docs/LEARNING.md#en-windows-o-cualquier-equipo-sin-apple-silicon).

## Trabajar en el código

- Pruebas: `uv run python -m unittest`. Interfaz: `cd studio-ui && npm run build`, que escribe en `narracut/studio/ui`.
- El audio original es inmutable. Los registros `colaboracion/<nombre>.jsonl` solo crecen, así que no los edites a mano.
- Los archivos temporales, las capturas y los informes van fuera del repositorio.
