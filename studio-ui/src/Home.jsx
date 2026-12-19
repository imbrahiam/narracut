import "./navigation.css";
import { Opening } from "./Pipeline";
import { Assistant } from "./Assistant";
import { Commands } from "./Commands";
import { Avatar } from "./Avatar";
import React, { useEffect, useState } from "react";
import {
  AudioLines,
  PanelLeft,
  Search,
  FolderOpen,
  Folder,
  FileAudio,
  Sun,
  Moon,
  Monitor,
  House,
  History,
  Ellipsis,
  X,
  Library,
  CloudDownload,
} from "lucide-react";
import { Button } from "./components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from "./components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
} from "./components/ui/dropdown-menu";

const themes = {
  system: ["Sistema", Monitor],
  light: ["Claro", Sun],
  dark: ["Oscuro", Moon],
};
export function ThemeOptions({ theme, change }) {
  return (
    <>
      <DropdownMenuLabel className="themeLabel">Apariencia</DropdownMenuLabel>
      <DropdownMenuRadioGroup value={theme} onValueChange={change}>
        {Object.entries(themes).map(([id, [name, Icon]]) => (
          <DropdownMenuRadioItem key={id} value={id} className="themeOption">
            <Icon />
            {name}
          </DropdownMenuRadioItem>
        ))}
      </DropdownMenuRadioGroup>
    </>
  );
}
function Theme({ theme, change }) {
  const [name, Icon] = themes[theme];
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <button
          className="themeSwitch"
          title={"Apariencia · " + name}
          aria-label={"Apariencia · " + name}
        >
          <Icon />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent side="top" align="end" sideOffset={8}>
        <ThemeOptions theme={theme} change={change} />
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
function elapsed(at) {
  if (!at) return "";
  const m = Math.floor((Date.now() - at) / 60000);
  return m < 1
    ? "Ahora"
    : m < 60
      ? m + " min"
      : m < 1440
        ? Math.floor(m / 60) + " h"
        : Math.floor(m / 1440) + " d";
}
export function Home({
  assistant,
  opening,
  cmd,
  theme,
  change,
  project,
  children,
  commands,
}) {
  const editing = !!project;
  const [rows, setRows] = useState([]),
    [me, setMe] = useState(""),
    [joining, setJoining] = useState(false),
    [code, setCode] = useState(""),
    [joinName, setJoinName] = useState(""),
    [collapsed, collapse] = useState(false);
  // Who is using Sona here: the collaboration name, or the account name until one is saved.
  useEffect(() => {
    cmd("profile").then((v) => v?.name && setMe(v.name));
    const onState = (event) => {
      const [name, x] = event.detail;
      if ((name === "state" || name === "loaded") && x?.author)
        setMe(x.collab?.author || x.author);
    };
    window.addEventListener("studio", onState);
    return () => window.removeEventListener("studio", onState);
  }, []);
  const search = () => commands.open("all");
  const shortcut = navigator.platform.includes("Mac") ? "⌘K" : "Ctrl K";
  function navigate(event) {
    if (
      event.target.closest("[role=menu]") ||
      event.altKey ||
      event.ctrlKey ||
      event.metaKey
    )
      return;
    if (event.key === " " && event.target.tagName === "BUTTON") {
      event.stopPropagation();
      return;
    }
    if (event.key === "Escape" && editing && window.innerWidth <= 1110) {
      event.preventDefault();
      event.stopPropagation();
      collapse(true);
      return;
    }
    if (!["ArrowUp", "ArrowDown", "Home", "End"].includes(event.key)) return;
    const buttons = event.currentTarget.querySelectorAll("button.navItem");
    const active =
      event.target.closest(".recentRow")?.querySelector(".navItem") ??
      event.target;
    const index = Array.from(buttons).indexOf(active);
    if (index < 0) return;
    event.preventDefault();
    event.stopPropagation();
    const next = {
      ArrowUp: Math.max(0, index - 1),
      ArrowDown: Math.min(buttons.length - 1, index + 1),
      Home: 0,
      End: buttons.length - 1,
    }[event.key];
    buttons[next].focus();
  }
  useEffect(() => {
    const refresh = () => cmd("library").then((data) => setRows(data || []));
    const onChange = (event) => {
      if (event.detail[0] === "libraryChanged") refresh();
    };
    refresh();
    window.addEventListener("studio", onChange);
    function outside(e) {
      if (
        editing &&
        window.innerWidth <= 1110 &&
        !e.target.closest("nav,header,[role=menu],[role=dialog]")
      )
        collapse(true);
    }

    document.addEventListener("pointerdown", outside);
    return () => {
      window.removeEventListener("studio", onChange);
      document.removeEventListener("pointerdown", outside);
    };
  }, [project]);
  useEffect(() => {
    if (editing && window.innerWidth <= 1110) collapse(true);
    if (!editing) collapse(false);
  }, [project]);
  const load = (type) => {
    cmd("open", type);
  };
  const recent = (r) => {
    if (r.path !== project) cmd("recent", r.path);
  };
  return (
    <div
      hidden={!assistant.entered}
      className={
        "library" +
        (opening ? " loadingProject" : editing ? " editing" : "") +
        (collapsed ? " folded" : "")
      }
      onMouseDown={(e) => {
        if (
          e.button === 0 &&
          e.target.closest("header,.railTools") &&
          !e.target.closest("button")
        )
          cmd("drag");
      }}
    >
      {assistant.entered && !opening && commands.scope && (
        <Commands
          key={commands.scope}
          {...commands}
          project={project}
          rows={rows}
          load={load}
          recent={recent}
        />
      )}
      <nav
        id="projectsRail"
        aria-label="Proyectos"
        inert={collapsed || !!opening}
        onKeyDown={navigate}
      >
        <div className="railTools">
          <button
            title="Ocultar proyectos"
            aria-expanded={!collapsed}
            aria-controls="projectsRail"
            onClick={() => collapse(true)}
          >
            <PanelLeft />
          </button>
          {editing ? (
            <button title="Volver a proyectos" onClick={() => cmd("home")}>
              <House />
            </button>
          ) : (
            rows.length > 0 && (
              <button
                title={"Abrir último proyecto · " + rows[0].name}
                onClick={() => recent(rows[0])}
              >
                <History />
              </button>
            )
          )}
        </div>
        <button
          className="navItem railSearchAction"
          aria-keyshortcuts="Control+K Meta+K"
          onClick={search}
        >
          <Search /> Buscar <kbd>{shortcut}</kbd>
        </button>
        <button className="navItem" onClick={() => load("audio")}>
          <FileAudio />
          Nuevo proyecto
        </button>
        <button className="navItem" onClick={() => load("project")}>
          <FolderOpen />
          Abrir proyecto
        </button>
        <button className="navItem" onClick={() => load("folder")}>
          <Folder />
          Abrir montaje
        </button>
        <button
          className="navItem"
          onClick={() => {
            setJoinName(me);
            setJoining(true);
          }}
        >
          <CloudDownload />
          Unirse con código
        </button>
        <h2>Recientes</h2>
        <div className="recentList">
          {rows.map((r) => (
            <div key={r.path} className="recentRow">
              <button
                className={
                  (opening?.path ?? project) === r.path
                    ? "navItem chosen"
                    : "navItem"
                }
                aria-current={
                  (opening?.path ?? project) === r.path ? "page" : undefined
                }
                title={r.path}
                onClick={() => recent(r)}
              >
                <AudioLines />
                <span>{r.name}</span>
                <small>{elapsed(r.at)}</small>
              </button>
              <button
                className="forget"
                title="Quitar de Recientes"
                aria-label={"Quitar " + r.name + " de Recientes"}
                onClick={async (event) => {
                  const button = event.currentTarget;
                  const row = button.closest(".recentRow");
                  const next =
                    row.nextElementSibling ?? row.previousElementSibling;
                  const result = await cmd("forget", r.path);
                  if (!result) return;
                  if (document.activeElement === button) {
                    const replacement =
                      next?.querySelector(".navItem") ??
                      button.closest("nav").querySelector(".railSearchAction");
                    replacement.focus();
                  }
                  setRows(result);
                }}
              >
                <X />
              </button>
            </div>
          ))}

          {!rows.length && <p>Aún no hay proyectos recientes</p>}
        </div>
        <div className="railFoot">
          <Avatar name={me || "Sona"} size={26} />
          <span className="railUser" title={me}>
            {me || "Sona"}
          </span>
          <div className="push" />
          <Theme {...{ theme, change }} />
        </div>
      </nav>
      <Dialog open={joining} onOpenChange={setJoining}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Unirse a un montaje</DialogTitle>
            <DialogDescription>
              Pega el código que te pasaron y elige una carpeta. Sona baja el proyecto y te pide
              tu copia del audio original.
            </DialogDescription>
          </DialogHeader>
          <form
            className="collab"
            onSubmit={(e) => {
              e.preventDefault();
              setJoining(false);
              cmd("joinCode", [code.trim(), joinName.trim() || null]);
            }}
          >
            <label>
              Tu nombre
              <input value={joinName} maxLength={40} onChange={(e) => setJoinName(e.target.value)} />
            </label>
            <label>
              Código
              <input
                value={code}
                placeholder="https://sona.brahiam.com#…"
                onChange={(e) => setCode(e.target.value)}
              />
            </label>
            <Button type="submit" disabled={!code.includes("#") || !joinName.trim()}>
              <CloudDownload />
              Elegir carpeta y unirse
            </Button>
          </form>
        </DialogContent>
      </Dialog>
      {opening && (
        <Opening
          {...opening}
          name={rows.find((r) => r.path === opening.path)?.name || opening.name}
        />
      )}
      {editing && (
        <div className="session">
          {children(
            collapsed,
            () => collapse(!collapsed),
            rows.find((r) => r.path === project)?.name,
          )}
        </div>
      )}
      <div className="workspace" hidden={editing}>
        <div className="railTools">
          {collapsed && (
            <button
              title="Mostrar proyectos"
              aria-expanded="false"
              aria-controls="projectsRail"
              onClick={() => collapse(false)}
            >
              <PanelLeft />
            </button>
          )}
          <div className="push" />
          <DropdownMenu>
            <DropdownMenuTrigger aria-label="Opciones">
              <Ellipsis />
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <ThemeOptions theme={theme} change={change} />
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={() => load("folder")}>
                <Folder />
                Abrir montaje
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
          <button title="Buscar proyectos" onClick={search}>
            <Library />
          </button>
        </div>
        <Assistant
          {...assistant}
          cmd={cmd}
          search={search}
          load={load}
          editing={editing}
        />
      </div>
    </div>
  );
}
