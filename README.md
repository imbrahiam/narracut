# Sona

Sona es una aplicación local para editar narraciones largas en español. El montaje utiliza el WAV original, conserva sus coordenadas en muestras y permite revisar cada toma en REAPER. `narracut` es el nombre interno del paquete y de algunas herramientas de línea de comandos.

[Sona](docs/STUDIO.md) permite escuchar, corregir y exportar el montaje desde una aplicación local de escritorio.

## Inicio

Desde la raíz, con Python 3.12, uv y FFmpeg instalados, ejecuta

```sh
uv sync --locked
uv run python -m unittest
uv run python -m narracut init work/nueva /ruta/narracion.wav
uv run python -m narracut status work/nueva
uv run python -m narracut clip work/nueva 0
```

El flujo ordinario exige decisiones editoriales antes del render. La reconstrucción guiada por una edición existente dispone de su propio historial de versiones.

- [Edición, transcripción, revisión y entrega](docs/AUDIO.md)
- [Modelo local de edición, entrenamiento y evaluación](docs/LEARNING.md)
- [Guía para agentes](.agents/skills/narracut/SKILL.md) · [Preparar un equipo para colaborar](AGENTS.md)
- [Fuentes y viñetas](docs/VISUAL.md) · [Plan audiovisual](docs/ROADMAP.md) · [Ensayos iniciales](docs/ENSAYOS.md)

Para evaluar tomas desde el WAV con los modelos locales instalados, usa `work/asr-lab/env/bin/python -m narracut.learning FUENTE.wav work/learning/nueva --boundaries`. Para probar los empalmes interiores y la segunda escucha de huecos usa una carpeta nueva y añade `--session obra-sesion-01 --render context`. Consulta la [guía de entrenamiento y evaluación 04](docs/LEARNING.md#empalmes-interiores-y-evaluación-04).

## Instalar Sona

Descarga la versión de tu equipo en la página de *Releases* del repositorio:

- `Sona-macos-arm64.zip` para Mac con Apple Silicon. Descomprime, mueve `Sona.app` a Aplicaciones y la primera vez ábrela con clic derecho → Abrir, porque la app no está firmada por Apple.
- Quien colabora en un montaje no necesita acceso al repositorio. Con el código de invitación, en PowerShell: `powershell -ExecutionPolicy Bypass -File install-windows.ps1 -Code "https://sona.brahiam.com#clave"`. Sona se descarga del servidor de colaboración, se comprueba su huella y desde entonces se actualiza sola. Las versiones se suben a ese servidor con `packaging/publish-update.sh vX.Y.Z`.
- En Windows, lo más sencillo es `install-windows.ps1` de la misma página: en PowerShell, `powershell -ExecutionPolicy Bypass -File install-windows.ps1` descarga la versión de tu equipo, la instala en `%LOCALAPPDATA%\Programs\Sona` sin pedir administrador, evita el bloqueo de SmartScreen sobre sus archivos, crea los accesos de Inicio y escritorio y comprueba que arranca. Con un zip ya descargado añade `-Zip ruta\Sona-windows-x64.zip`.
- `Sona-windows-x64.zip` para Windows en Intel o AMD y `Sona-windows-arm64.zip` para Windows en ARM (es la app x64, probada en ARM, que Windows ejecuta con su emulación integrada, porque Qt no publica su motor web para Windows ARM). El instalador Setup se publica solo para x64. En ARM, descomprime y abre `Sona\Sona.exe`; si SmartScreen avisa, elige «Más información» → «Ejecutar de todos modos».

Para ejecutarla desde el código, clona el repositorio, instala [uv](https://docs.astral.sh/uv/) y abre `Sona.app` (Mac) o `Sona.cmd` (Windows), o ejecuta `uv run --locked --extra studio python -m narracut.studio.desktop`. Para compartir un montaje con otra persona consulta [Colaborar](docs/STUDIO.md).

Los paquetes se generan con `packaging/sona.spec`. Al publicar una etiqueta `v*`, GitHub Actions compila Windows x64 y ARM64; el paquete de Mac se compila en la Mac con `uv run --locked --extra studio --with pyinstaller pyinstaller packaging/sona.spec`.

## Carpetas

`narracut/` agrupa audio, transcripción (`asr`), revisión, análisis y herramientas visuales. Las pruebas están en `tests/`, los perfiles en `references/` y la configuración del catálogo en `config/`.

Cada máquina mantiene sus archivos privados fuera de Git. `data/` guarda originales y anotaciones. `work/` contiene sesiones, modelos y cachés. `reports/` conserva mediciones e índices. `deliveries/` reúne una carpeta por entrega con audio, proyecto editable, tiempos e informe técnico. Para trasladar una entrega, copia su carpeta completa.
