# Preparar viñetas para la edición

La ruta habitual usa HTTP, Pillow y la caché local. No requiere navegador, Playwright ni capturas de pantalla. En macOS, Vision realiza OCR local en inglés y español mediante un ejecutable Swift compilado una vez. Sin Swift, usar --no-ocr y revisar el texto visualmente. Sin fuente directa, el agente puede consultar el lector en un navegador como alternativa manual.

## Encontrar la obra

Consultar reports/sources.json antes de hacer peticiones. config/channel.json recoge alias propuestos a partir de 29 listas del canal y Jungle Juice. Los nombres son hipótesis. El índice consultó WEBTOON en inglés y español, Tapas, MangaDex y TVmaze. Las fichas también enlazan catálogos y editoriales de origen cuando existen. related no garantiza acceso a imágenes. Los resultados community proceden de WEBTOON Canvas. Comprobar autor, protagonistas, edición, idioma y al menos dos detalles de la escena antes de asignarla.

```sh
uv run python -m narracut.visual.sources --channel
uv run python -m narracut.visual.sources "Jungle Juice" "Jugo de Jungla" --episode 30
uv run python -m narracut.visual.acquire chapters 496b7402-6272-46b5-bf99-1f216acd20df 1 --lang en
```

Las consultas de títulos se reutilizan durante siete días. Los valores fallback son búsquedas preparadas para el agente. Si faltan resultados, buscar en internet el título en otros idiomas junto con el protagonista, editorial y evento. Para anime distinguir temporada, adaptación y episodio. TVmaze no proporciona fotogramas. Un título en español puede diferir del nombre de publicación. Mantener las ediciones separadas y registrar la URL utilizada. Si hay acceso restringido, recurrir a otra edición accesible o a imágenes locales proporcionadas.

## Descargar solo lo necesario

```sh
uv run python -m narracut.visual.acquire panels 'https://www.webtoons.com/en/action/jungle-juice/episode-1/viewer?title_no=2480&episode_no=1' work/jungle-test --start 8 --count 9
uv run python -m narracut.visual.acquire panels https://tapas.io/episode/2095753 work/tapas-test --start 3 --count 3
uv run python -m narracut.visual.acquire panels https://mangadex.org/chapter/ce0d9c0c-9c32-498c-8d36-7a86d8e2c62e work/cajas-test --start 3 --count 2
uv run python -m narracut.visual.find_panel "Suchan Jang college student"
uv run python -m narracut.visual.find_panel "torture slowly" --url https://mangadex.org/chapter/ce0d9c0c-9c32-498c-8d36-7a86d8e2c62e
```

Los números de start y count se refieren a fragmentos del lector, desde 1. Se incorpora un vecino a cada lado cuando existe. Para fuentes distintas, usar archivos consecutivos locales del mismo ancho con `uv run python -m narracut.visual.scenes work/nueva imagen01.png imagen02.png`. Se admiten hasta 60 megapíxeles por ventana. Para capítulos largos dividir en ventanas solapadas y descartar duplicados tras revisar. En caché se guardan originales y huellas. Usar una carpeta de salida distinta si cambia el intervalo.

## Revisar y separar

Abrir review.jpg primero. scenes.json contiene tamaño, texto, advertencias y coordenadas sobre strip.png en píxeles con fin exclusivo. window.json identifica la edición y los archivos que intervienen. Los PNG completos conservan los píxeles RGB decodificados. La miniatura JPEG es solo para revisión. Los bordes del lector no definen los cortes.

El detector busca separaciones claras u oscuras de al menos 64 filas y protege las cajas de texto detectado. El OCR puede omitir letras estilizadas. Revisar check_window_edge ampliando el intervalo. Si aparece possible_multiple_panels, inspeccionar la composición. Para dos paneles con separación diagonal clara probar `uv run python -m narracut.visual.refine work/tapas-test 5` en una carpeta sin separación previa. El resultado queda en split-005 con transparencias y la línea de separación. Si falla, conservar el grupo y revisar en contexto. Nunca forzar un corte que cruce un diálogo.

La revisión debe verificar las esquinas, los globos completos, el orden y la ausencia de contenido de la escena contigua. Todos los resultados comienzan en needs_review. La búsqueda local compara palabras, no traduce y no valida una escena por sí sola. El capítulo 1 de Zombie Cajas corresponde a la apertura del video publicado. No identifica el capítulo del inicio del MP3 que comienza más de dos horas después.
