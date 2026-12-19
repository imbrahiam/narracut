import React, { useEffect, useState } from "react";
import { RotateCcw, History, TriangleAlert, Cloud, CloudOff, Copy, Check } from "lucide-react";
import { Button } from "./components/ui/button";
import { Avatar, samePerson } from "./Avatar";

function stamp(frame, rate) {
  const s = Math.round((frame || 0) / rate);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function ago(seconds) {
  const s = Math.max(0, Date.now() / 1000 - seconds);
  if (s < 60) return "ahora";
  if (s < 3600) return `hace ${Math.floor(s / 60)} min`;
  if (s < 86400) return `hace ${Math.floor(s / 3600)} h`;
  return new Date(seconds * 1000).toLocaleDateString();
}

// Sync over the internet: the code to invite someone, or the field to join with one.
function Sync({ p, cmd, adopt, name }) {
  const [code, setCode] = useState("");
  const [copied, setCopied] = useState(false);
  const s = p.sync;
  if (s)
    return (
      <div className="sync">
        {s.error ? <CloudOff className="warn" /> : <Cloud />}
        <div>
          <b>{s.error ? "Sin sincronizar" : "Sincronizado por internet"}</b>
          <small>{s.error || (s.at ? `${s.server} · ${ago(s.at)}` : s.server)}</small>
        </div>
        <Button
          size="sm"
          variant="secondary"
          title="Copia el código para que otra persona se una a este montaje"
          onClick={() =>
            cmd("copyChat", s.code).then(() => {
              setCopied(true);
              setTimeout(() => setCopied(false), 1600);
            })
          }
        >
          {copied ? <Check /> : <Copy />}
          {copied ? "Copiado" : "Copiar código"}
        </Button>
      </div>
    );
  return (
    <form
      className="sync"
      onSubmit={(e) => {
        e.preventDefault();
        cmd("sync", ["join", code, name || null]).then((d) => d && adopt(d));
      }}
    >
      <Cloud />
      <label>
        ¿Te invitaron? Pega el código
        <input
          value={code}
          placeholder="https://sona.brahiam.com#…"
          onChange={(e) => setCode(e.target.value)}
        />
      </label>
      <Button type="submit" size="sm" variant="secondary" disabled={!code.includes("#") || p.manual}>
        Unirse
      </Button>
    </form>
  );
}

// Shared editing: who is working, every change in order, and safe ways back.
export function Collab({ p, cmd, adopt }) {
  const [name, setName] = useState(p.collab?.author || p.author || "");
  const [history, setHistory] = useState(null);
  const shared = p.collab;
  const refresh = () => shared && cmd("collab", ["history"]).then((h) => h && setHistory(h));
  useEffect(() => {
    refresh();
  }, [shared?.author, p.revision]);
  const act = (args) => cmd("collab", args).then((d) => d && adopt(d));
  if (!shared)
    return (
      <div className="collab">
      <form
        className="collab"
        onSubmit={(e) => {
          e.preventDefault();
          act(["enable", name]);
        }}
      >
        <p className="explain">
          Cada persona guarda sus cambios en su propio archivo dentro de la carpeta
          colaboracion del montaje, así nadie pisa el trabajo de otro. Comparte la carpeta
          del montaje con iCloud Drive, Dropbox o Syncthing, con el mismo nombre de carpeta
          en cada equipo; cada persona necesita su copia del crudo. Los cambios de los demás
          aparecen solos en unos segundos, y su línea marca dónde está escuchando cada quien.
        </p>
        <label>
          Tu nombre
          <input
            value={name}
            maxLength={40}
            placeholder="Nombre de esta máquina"
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        <p className="explain">
          Viene sugerido el nombre de esta máquina. Usa un nombre propio si otro equipo
          podría llamarse igual: firma tus archivos y el historial.
        </p>
        <Button type="submit" disabled={!name.trim() || p.manual}>
          Activar colaboración
        </Button>
        {p.manual && (
          <p className="explain">Abre un montaje con carpeta para colaborar.</p>
        )}
      </form>
      <Sync {...{ p, cmd, adopt, name }} />
      </div>
    );
  return (
    <div className="collab">
      <Sync {...{ p, cmd, adopt, name }} />
      <div className="people">
        {shared.people.map((person) => {
          const zone = shared.territories?.find((t) => samePerson(t.author, person.name));
          const mine = samePerson(person.name, shared.author);
          return (
            <div key={person.name}>
              <Avatar name={person.name} size={28} />
              <span>
                <b>{person.name}</b>
                <small>
                  {person.changes} cambios · {ago(person.time)}
                </small>
              </span>
              {zone && shared.territories.length > 1 && (
                <small className="part">
                  {mine ? "Tu parte" : "Su parte"} {stamp(zone.a, p.rate)}–{stamp(zone.b, p.rate)}
                </small>
              )}
            </div>
          );
        })}
      </div>
      {history?.conflicts > 0 && (
        <p className="explain warn">
          <TriangleAlert />
          {history.conflicts === 1
            ? "Dos personas editaron el mismo audio a la vez. Quedó el último cambio; escúchalo o deshaz el que sobre."
            : `${history.conflicts} ediciones simultáneas sobre el mismo audio. Quedó el último cambio de cada una; escúchalas o deshaz los que sobren.`}
        </p>
      )}
      <div className="history" role="list" aria-label="Historial común">
        {(history?.changes || []).map((c) => (
          <div
            role="listitem"
            key={c.id}
            className={[c.undone && "undone", c.conflict && "conflict"].filter(Boolean).join(" ")}
          >
            <Avatar name={c.author} size={24} />
            <div>
              <b>{c.label}</b>
              <small>
                {c.author} · {ago(c.time)}
                {c.undone ? " · deshecho" : ""}
                {c.conflict ? " · simultáneo" : ""}
              </small>
            </div>
            {!c.undone && (
              <Button
                size="sm"
                variant="ghost"
                title={c.revert ? "Volver a aplicar el cambio deshecho" : "Deshacer solo este cambio"}
                onClick={() => act(["revert", c.id])}
              >
                <RotateCcw />
                {c.revert ? "Rehacer" : "Deshacer"}
              </Button>
            )}
            <Button
              size="sm"
              variant="ghost"
              title="Dejar el montaje como estaba tras este cambio. Se puede deshacer."
              onClick={() => act(["restore", c.id])}
            >
              <History />
              Volver aquí
            </Button>
          </div>
        ))}
      </div>
      <form
        className="rename"
        onSubmit={(e) => {
          e.preventDefault();
          act(["rename", name]);
        }}
      >
        <label>
          Colaboras como
          <input value={name} maxLength={40} onChange={(e) => setName(e.target.value)} />
        </label>
        <Button type="submit" size="sm" variant="secondary" disabled={!name.trim() || name === shared.author}>
          Cambiar nombre
        </Button>
      </form>
    </div>
  );
}
