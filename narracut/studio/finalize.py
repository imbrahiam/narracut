"""Finish a montage without a person in the loop, ready for a final listen and export.

    python -m narracut.studio.finalize PROJECT [--revisar | --cola]

By default Astra hears and reads the whole recording, decides every word, listens to the
finished montage and leaves in the queue only what it was not sure about (`readthrough`).

--cola keeps the earlier method, which only listens to the spots the local model flagged:

1. Astra listens to every open review and its exact cuts and restores are applied,
   whatever the certainty except "baja". They are machine edits: corrections never
   count them as human decisions.
2. Astra listens again wherever the audio changed, as an independent validation of the
   result, and fixes what it still hears, up to `rounds` times per review.
3. A story reviewer reads the montage's words, with the context that this is the
   narration of a YouTube anime recap, and flags edits that break the plot: unfinished
   sentences, lost names, repeated sentences, jumps. Each flag becomes a review ("trama")
   that Astra hears and fixes like the rest.

With --revisar the older review-first mode is enabled. With --cola nobody reviews after Astra:
it may not answer "revisar", it decides as the
video's editor what belongs in the recap, and its exact cuts and restores are applied whatever
the certainty or length. Open verdicts from earlier ordinary listenings are heard again to be
decided; resolved ones stand.

Reviews already confirmed by a person are left alone.
A report is written to cierre.json in the project. The previous studio.json and
pendientes.csv are kept with a .antes suffix when the story review adds reviews.
"""

import argparse
import csv
import hashlib
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import astra, collab, readthrough, sync, triage
from .engine import Project

STORY_WORDS = 320  # words per story chunk
STORY_OVERLAP = 40

STORY = (
    "Eres el editor final de la voz en off de un video de YouTube que resume un anime, narrado en "
    "español dominicano. Lees la transcripción de lo que queda en el montaje después de cortar tomas "
    "repetidas, falsos comienzos y ruidos. El ASR puede escribir mal nombres propios: eso no es un error "
    "del montaje. Busca solo errores que deja la edición y que el público notaría: frases de la trama "
    "que quedan incompletas o se saltan algo necesario para entender la historia, una palabra o nombre "
    "cortado a medias, la misma frase o idea dicha dos veces seguidas (toma repetida que sobrevivió), "
    "un falso comienzo que quedó, o un mensaje del narrador al editor o a alguien de la casa. Los "
    "comentarios, chistes y la despedida al público son parte del video y se quedan. Sé estricto: "
    "señala solo lo que claramente está mal. Devuelve solo JSON "
    '{"problemas":[{"desde":k,"hasta":m,"tipo":"incompleta|repetida|cortada|falso_comienzo|mensaje",'
    '"nota":"frase breve en español"}]} con los índices de las palabras del montaje afectadas; '
    'lista vacía si todo está bien. Transcripción del montaje, [índice] palabra:\n'
)


AUTHOR = "Astra"
PAUSED = 75  # exit code: Astra ran out of quota; run again later to resume


class Paused(Exception):
    """Astra stopped answering (quota or outage). Heard items stay cached."""


def share(root, p):
    """Edit as the collaborator "Astra", so people can keep editing in Sona meanwhile."""
    folder = root / collab.FOLDER
    folder.mkdir(exist_ok=True)
    p.attach(collab.Log(folder, AUTHOR, p.key))
    return p


def listen_all(p, indices, workers, log, decide=False):
    """Listen, and return (index, message, exception) for every item that failed."""
    failures = {}
    started = time.time()
    triage.run(
        p,
        lambda *_: None,
        threading.Event(),
        workers=workers,
        indices=tuple(indices),
        streak=8,
        decide=decide,
        failures=failures,
    )
    log(f"escucha de {len(indices)} avisos en {time.time() - started:.0f} s, {len(failures)} fallos")
    return [(i, str(exc), exc) for i, exc in sorted(failures.items())]


def provider_errors(errors):
    """Failures of Astra itself (quota, outage), which stop the run, as opposed to one
    malformed answer, which only leaves its own review open."""
    return [e for e in errors if not isinstance(e[2], (triage.Invalid, json.JSONDecodeError))]


def accept(p, rounds, decide=False):
    """Apply every actionable exact suggestion once more per review, up to `rounds`.
    A decided verdict is applied whatever its certainty."""
    applied = []
    for i in range(len(p.queue)):
        if str(i) in p.checked:
            continue
        result = triage.cached(p, i)
        if not result or (result.get("certeza") == "baja" and not result.get("decidido")):
            continue
        decided = decide and result.get("decidido") is True
        edits = triage.outside(p, triage.suggested(p, i, result, partial=decided))
        keep = result["accion"] == "restaurar"
        history = p.astra.get(str(i), [])
        if not keep:
            # Astra already brought this audio back for this review: when it contradicts
            # itself the audio stays, or two cached verdicts would undo each other forever.
            restored = [h for h in history if len(h) > 2]
            edits = [e for e in edits if not any(e[0] < y and e[1] > x for x, y, *_ in restored)]
        if not edits or len(history) >= 4 * rounds:
            continue
        p.edit_many(edits, keep, index=i, machine=True)
        applied.append({"index": i, "accion": result["accion"], "edits": [list(e) for e in edits],
                        "seconds": round(sum(b - a for a, b in edits) / p.rate, 2)})
    return applied


def montage_words(p):
    """Crudo words that are heard in the montage, in order."""
    spans, k, out = p.spans, 0, []
    for w in triage.words(p):
        mid = (w[0] + w[1]) // 2
        while k < len(spans) and spans[k][1] <= mid:
            k += 1
        if k < len(spans) and spans[k][0] <= mid:
            out.append(w)
    return out


def story(p, log, ask=None, workers=4):
    """Plot problems as (a, b, note) source intervals."""
    ask = ask or (lambda prompt: astra.ask(prompt, "medium"))
    heard = montage_words(p)
    found = {}
    step = STORY_WORDS - STORY_OVERLAP
    chunks = [heard[s:s + STORY_WORDS] for s in range(0, max(1, len(heard) - STORY_OVERLAP), step)]

    cache = Path(p.origin) / "trama"
    cache.mkdir(exist_ok=True)

    def review(chunk):
        text = " ".join(f"[{k}] {w[2]}" for k, w in enumerate(chunk))
        saved = cache / (hashlib.sha256((STORY + text).encode()).hexdigest()[:24] + ".json")
        if saved.exists():
            return chunk, json.loads(saved.read_text(encoding="utf-8"))
        for attempt in range(3):
            try:
                answer = ask(STORY + text)
                saved.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
                return chunk, answer
            except (OSError, ValueError) as exc:
                if isinstance(exc, astra.Unavailable) or attempt == 2:
                    raise Paused(f"revisión de trama: {exc}") from exc
                time.sleep(2 ** (attempt + 1))

    edge = STORY_OVERLAP // 2
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, (chunk, answer) in enumerate(pool.map(review, chunks)):
            for item in answer.get("problemas") or []:
                k, m = item.get("desde"), item.get("hasta")
                if not (isinstance(k, int) and isinstance(m, int) and 0 <= k <= m < len(chunk)):
                    continue
                # A chunk starts and ends mid-sentence; its neighbour sees those words whole.
                if (n and k < edge) or (n < len(chunks) - 1 and m >= len(chunk) - edge):
                    continue
                a, b = chunk[k][0], chunk[m][1]
                note = f"{item.get('tipo', 'trama')} · {str(item.get('nota', '')).strip()}"[:160]
                found.setdefault((a // p.rate, b // p.rate), (a, b, note))
    log(f"revisión de trama: {len(found)} problemas en {len(heard)} palabras")
    return sorted(found.values())


def add_reviews(root, p, problems):
    """Append story reviews to the queue; indices of existing reviews do not change."""
    pending = root / "pendientes.csv"
    with pending.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0]) if rows else ["unidad", "riesgo", "inicio_original_s",
                                             "fin_original_s", "posicion_montaje_s", "texto", "decision"]
    if "fin_original_s" not in fields:
        fields.insert(fields.index("inicio_original_s") + 1, "fin_original_s")
    for a, b, note in problems:
        rows.append({"unidad": "", "riesgo": "trama", "inicio_original_s": round(a / p.rate, 3),
                     "fin_original_s": round(b / p.rate, 3), "posicion_montaje_s": "",
                     "texto": note, "decision": ""})
    state = (p.spans, p.checked, p.breaths, p.astra)
    for path in (root / "studio.json", pending):
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + ".antes"))
    tmp = pending.with_name("pendientes.csv.partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(pending)
    (root / "studio.json").unlink(missing_ok=True)  # the queue changed, so the key changes
    q = Project(root)
    q.astra = state[3]
    q.commit(state[0], state[1], state[2])
    return q


def replace_reviews(root, p, spots):
    """The queue after the whole recording was decided: what people confirmed, then the
    doubtful spots. The flags of the local model are settled and leave the queue."""
    pending = root / "pendientes.csv"
    with pending.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    first = len(p.queue) - len(rows)  # reviews that do not come from this file go before it
    kept = [i for i in range(len(rows)) if str(first + i) in p.checked]
    checked = {str(i): p.checked[str(i)] for i in range(first) if str(i) in p.checked}
    checked |= {str(first + n): p.checked[str(first + i)] for n, i in enumerate(kept)}
    fields = list(dict.fromkeys(["unidad", "riesgo", "inicio_original_s", "fin_original_s",
                                 "posicion_montaje_s", "texto", "decision", *(rows[0] if rows else [])]))
    rows = [rows[i] for i in kept] + [
        {"riesgo": readthrough.KEY, "inicio_original_s": round(a / p.rate, 3),
         "fin_original_s": round(b / p.rate, 3), "texto": note} for a, b, note in spots]
    for path in (root / "studio.json", pending):
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + ".antes"))
    tmp = pending.with_name("pendientes.csv.partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(pending)
    (root / "studio.json").unlink(missing_ok=True)  # the queue changed, so the key changes
    q = Project(root)
    # Earlier machine edits stay recorded, under keys that are not indices of this queue.
    q.astra = {f"previo-{k}" if k.isdecimal() else k: v for k, v in p.astra.items()}
    q.commit(p.spans, checked, p.breaths)
    return q


def read_all(root, p, report, workers, log):
    try:
        spots, report["reading"] = readthrough.run(p, workers=workers, log=log)
    except readthrough.Stopped as exc:
        raise Paused(f"lectura del crudo: {exc}") from exc
    p = share(root, replace_reviews(root, p, spots))
    exchange(root, log, publish=True)  # the other machines reopen on the new queue
    return p


def exchange(root, log, publish=False):
    """One exchange with the montage's relay, if it has one: Astra's work reaches the
    other machines without Sona open, and theirs arrives here. `publish` uploads the
    files that define the project, for when this run changed the queue."""
    config = sync.read_config(root)
    if config is None:
        return
    try:
        sync.step(root, {**config, "host": bool(config.get("host")) or publish})
    except (OSError, ValueError) as exc:
        log(f"sincronización: {exc}")


def syncing(root, log, every=15):
    """Exchange with the relay in the background until the returned event is set."""
    done = threading.Event()

    def loop():
        while not done.wait(every):
            exchange(root, log)

    if sync.read_config(root) is not None:
        threading.Thread(target=loop, daemon=True).start()
    return done


def run(project, rounds=3, workers=3, use_story=True, log=print, decide=False, read=False):
    root = Path(project)
    exchange(root, log)  # what the other machines did, before Astra hears anything
    p = share(root, Project(root))
    background = syncing(root, log)
    if not triage.words(p):
        raise ValueError("Falta palabras.json: prepara el montaje con narracut.studio.prepare.")
    report = {"started": time.strftime("%Y-%m-%d %H:%M"), "rounds": [], "story": [], "decide": decide}
    triage.publish_all(p)
    try:
        if read:
            p = read_all(root, p, report, workers + 2, log)
        else:
            p = passes(root, p, report, rounds, workers, use_story, log, decide)
        report["status"] = "listo"
    except Paused as exc:
        report["status"] = "pausado"
        report["paused"] = str(exc)
        log(f"pausado: {exc}. Lo escuchado queda guardado; vuelve a ejecutar para seguir.")
    try:
        return close(root, p, report, log, decide)
    finally:
        background.set()
        exchange(root, log)


def passes(root, p, report, rounds, workers, use_story, log, decide=False):
    heard = {}

    def rounds_of(p, label):
        for n in range(rounds):
            triage.adopt_shared(p, heard)  # verdicts other machines already got
            todo = [i for i in range(len(p.queue))
                    if str(i) not in p.checked and not triage.settled(p, i, decide)]
            if not todo:
                break
            errors = listen_all(p, todo, workers, log, decide)
            left = [i for i in todo if not triage.settled(p, i, decide)]
            p.merge()  # what people changed in Sona meanwhile, confirmations included
            applied = accept(p, rounds, decide)  # what was heard counts even if Astra stops now
            stopped = provider_errors(errors)
            if stopped and left:
                report["rounds"].append({"stage": label, "listened": len(todo) - len(left),
                                         "errors": len(errors), "applied": applied})
                raise Paused(f"{len(left)} avisos sin escuchar ({stopped[-1][1]}); "
                             f"{len(applied)} editados antes de pausar")
            if errors:
                log(f"{len(errors)} avisos con respuestas inválidas quedan abiertos: "
                    + ", ".join(f"{i} ({m})" for i, m, _ in errors[:8]))
            log(f"{label} {n + 1}: {len(applied)} avisos editados")
            report["rounds"].append({"stage": label, "listened": len(todo), "errors": len(errors),
                                     "applied": applied})
            if not applied:
                break
        return p

    p = rounds_of(p, "aceptar y validar")
    if use_story:
        problems = story(p, log, workers=workers + 1)
        report["story"] = [{"a": a, "b": b, "nota": note} for a, b, note in problems]
        if problems:
            # Back into the shared log, so the final round's edits reach Sona as well.
            p = share(root, add_reviews(root, p, problems))
            exchange(root, log, publish=True)  # the other machines reopen on the new queue
            p = rounds_of(p, "validación final")
    return p


def close(root, p, report, log, decide=False):
    p.merge()
    if decide:
        # A decided edit with nothing left to do on the current audio is resolved.
        for i in range(len(p.queue)):
            result = triage.cached(p, i)
            if (str(i) not in p.checked and result and not result["auto"]
                    and result.get("decidido") and result["accion"] in ("cortar", "restaurar")
                    and not triage.outside(p, triage.suggested(p, i, result, partial=True))):
                triage.resolve(p, i)
    final = triage.results(p)
    left = [
        {"index": i, "a": round(p.queue[i][0] / p.rate, 2), "accion": r and r["accion"],
         "texto": p.queue[i][3][:120], "sugerencia": (r or {}).get("sugerencia", "")}
        for i, r in enumerate(final)
        if str(i) not in p.checked and not (r and r.get("auto"))
    ]
    report.update(
        finished=time.strftime("%Y-%m-%d %H:%M"),
        reviews=len(p.queue),
        resolved=sum(1 for r in final if r and r.get("auto")),
        open=left,
        machine_edits=sum(len(v) for v in p.astra.values()),
        montage_seconds=round(sum(b - a for a, b in p.spans) / p.rate, 1),
    )
    out = root / "cierre.json"
    if out.exists():  # keep what earlier passes did
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            report["previous"] = [*old.pop("previous", []), old]
        except ValueError:
            pass
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"{report['status']}: {report['resolved']} resueltos, {len(left)} abiertos, montaje de {report['montage_seconds']} s")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-story", action="store_true")
    ap.add_argument("--oyente", metavar="MODELO",
                    help="otro modelo con audio que escucha en lugar de Astra; lo ya escuchado se conserva")
    way = ap.add_mutually_exclusive_group()
    way.add_argument("--revisar", action="store_true",
                     help="conservar la cola de revisión humana en vez del cierre automático")
    way.add_argument("--cola", action="store_true",
                     help="escuchar solo los avisos del modelo local, no toda la grabación")
    ap.add_argument("--wait", type=int, metavar="MINUTOS",
                    help="si Astra se queda sin cuota, reintentar cada MINUTOS hasta terminar")
    args = ap.parse_args()
    say = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    if args.oyente:
        astra.LISTENER = args.oyente
    while True:
        done = run(args.project, args.rounds, args.workers, not args.no_story, log=say,
                   decide=not args.revisar, read=not (args.revisar or args.cola))
        if done["status"] == "listo":
            break
        if not args.wait:
            raise SystemExit(PAUSED)
        say(f"reintento en {args.wait} min")
        time.sleep(args.wait * 60)
