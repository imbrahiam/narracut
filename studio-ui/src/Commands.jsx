import React, {
  useState,
  useRef,
  useLayoutEffect,
  useMemo,
  useId,
} from "react";
import {
  AudioLines,
  Search,
  Scissors,
  FolderOpen,
  FileAudio,
  ArrowUpFromLine,
  Flag,
  CornerDownLeft,
  Headphones,
} from "lucide-react";
import { Dialog, DialogContent, DialogTitle } from "./components/ui/dialog";
import { time } from "./time";
const normalize = (s) =>
  s
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
export function Commands({
  scope,
  close,
  rows,
  hasProject,
  project,
  reviews,
  rate,
  cuts,
  load,
  recent,
  review,
  audition,
  modal,
}) {
  const [query, search] = useState(""),
    [active, select] = useState(0),
    [limit, more] = useState(40);
  const list = useRef();
  const listId = useId();
  const [opener] = useState(() => document.activeElement);
  const keyboard = useRef(false);
  const executing = useRef(false);
  const entries = useMemo(() => {
    const items = [];
    const add = (Icon, label, hint, run, extra = "", path = "") =>
      items.push({
        Icon,
        label,
        hint,
        run,
        path,
        key: normalize(label + " " + hint + " " + extra),
      });
    if (scope === "all") {
      const folders = rows.map((r) =>
        r.path.split(/[\\/]/).slice(0, -1).reverse(),
      );
      for (const [index, r] of rows.entries()) {
        const folder = folders[index].find(
          (value, depth) =>
            value &&
            rows.every(
              (other, i) =>
                i === index ||
                other.name !== r.name ||
                folders[i][depth] !== value,
            ),
        );
        const repeated = rows.some(
          (other, i) => i !== index && other.name === r.name,
        );
        const hint =
          project === r.path
            ? "Abierto"
            : repeated
              ? folder || r.path.split(/[\\/]/).pop()
              : "Proyecto";
        add(
          AudioLines,
          r.name,
          hint,
          () => recent(r),
          "proyecto " + r.path,
          r.path,
        );
      }
      add(FileAudio, "Importar audio", "", () => load("audio"));
      add(FolderOpen, "Abrir proyecto", "", () => load("project"));
      add(FolderOpen, "Abrir montaje", "", () => load("folder"));
      if (hasProject) {
        add(ArrowUpFromLine, "Exportar audio", "", () => modal("export"));
        add(Headphones, "Exportaciones", "", () => modal("exports"));
      }
    }
    if (scope === "reviews")
      reviews.forEach((i) =>
        add(
          Flag,
          i.review?.oido || i.text,
          time(i.a / rate),
          () => review(i),
          i.reason + " " + i.text + " " + (i.review?.motivo || ""),
        ),
      );
    if (scope === "cuts")
      cuts.forEach(([a, b], i) =>
        add(
          Scissors,
          "Descarte " + (i + 1) + " · " + ((b - a) / rate).toFixed(2) + " s",
          time(a / rate, true),
          () => audition(a, b),
          "corte",
        ),
      );
    return items;
  }, [hasProject, project, reviews, rate, rows, cuts, scope]);
  const matches = useMemo(() => {
    const needle = normalize(query.trim());
    return needle ? entries.filter((i) => i.key.includes(needle)) : entries;
  }, [entries, query]);
  const selected = Math.min(active, matches.length - 1);
  useLayoutEffect(() => {
    if (keyboard.current)
      list.current?.children[selected]?.scrollIntoView({ block: "nearest" });
    keyboard.current = false;
  }, [selected, limit]);
  const run = (i) => {
    if (i) {
      executing.current = true;
      close();
      i.run();
    }
  };
  const title =
    scope === "cuts"
      ? "Escuchar descartes"
      : scope === "reviews"
        ? "Buscar fragmentos"
        : "Buscar proyectos y acciones";
  return (
    <Dialog open onOpenChange={(v) => !v && close()}>
      <DialogContent
        className="commands"
        onCloseAutoFocus={(event) => {
          if (!executing.current && opener?.isConnected) {
            event.preventDefault();
            opener.focus({ preventScroll: true });
          }
        }}
        aria-describedby={undefined}
        showCloseButton={false}
      >
        <DialogTitle className="sr-only">{title}</DialogTitle>
        <div className="commandInput">
          <Search aria-hidden="true" />
          <input
            autoFocus
            role="combobox"
            aria-autocomplete="list"
            aria-expanded="true"
            aria-controls={listId}
            aria-activedescendant={
              selected >= 0 ? listId + "-" + selected : undefined
            }
            autoComplete="off"
            spellCheck={false}
            placeholder={title}
            aria-label={title}
            value={query}
            onChange={(e) => {
              search(e.target.value);
              select(0);
              more(40);
              list.current.scrollTop = 0;
            }}
            onKeyDown={(e) => {
              if (e.nativeEvent.isComposing) return;
              if (e.key === "Enter") {
                e.preventDefault();
                run(matches[selected]);
                return;
              }
              if (
                !matches.length ||
                e.altKey ||
                e.metaKey ||
                e.ctrlKey ||
                e.shiftKey
              )
                return;
              if (
                !["ArrowUp", "ArrowDown", "PageUp", "PageDown"].includes(e.key)
              )
                return;
              const step = e.key.startsWith("Page")
                ? Math.max(
                    1,
                    Math.floor(
                      list.current.clientHeight /
                        list.current.firstElementChild.offsetHeight,
                    ),
                  )
                : 1;
              const delta = e.key.endsWith("Down") ? step : -step;
              e.preventDefault();
              const next = Math.max(
                0,
                Math.min(matches.length - 1, selected + delta),
              );
              if (next === selected) return;
              keyboard.current = true;
              if (next >= limit) more(next + 40);
              select(next);
            }}
          />
          <button aria-label="Cerrar búsqueda" onClick={close}>
            Esc
          </button>
        </div>
        <div
          className="commandList"
          id={listId}
          aria-label={title}
          role="listbox"
          ref={list}
          onScroll={(e) => {
            const l = e.currentTarget;
            if (
              l.scrollHeight - l.scrollTop - l.clientHeight < 100 &&
              limit < matches.length
            )
              more(limit + 40);
          }}
        >
          {matches.slice(0, limit).map(({ Icon, label, hint, path }, i) => (
            <button
              key={i}
              id={listId + "-" + i}
              title={path || label}
              role="option"
              aria-selected={i === selected}
              aria-setsize={matches.length}
              aria-posinset={i + 1}
              tabIndex={-1}
              className={i === selected ? "chosen" : ""}
              onMouseDown={(event) => event.preventDefault()}
              onMouseMove={() => {
                if (i !== selected) select(i);
              }}
              onClick={() => run(matches[i])}
            >
              <Icon />
              <span>{label}</span>
              <small>{hint}</small>
              <CornerDownLeft className="enterHint" aria-hidden="true" />
            </button>
          ))}
        </div>
        {!matches.length && (
          <p className="commandEmpty" role="status">
            Sin resultados
          </p>
        )}
      </DialogContent>
    </Dialog>
  );
}
