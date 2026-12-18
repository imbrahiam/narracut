import React from "react";
import { Check, ChevronDown, RefreshCw, AudioLines } from "lucide-react";
import { ChatGPT } from "./ChatGPT";
import {
  DropdownMenu,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
} from "./components/ui/dropdown-menu";
export function modelLabel(id) {
  return id?.replace(/^gpt-([\d.]+)-astra$/i, "$1 Astra") || "Astra";
}
const levelName = (v) =>
  ({
    minimal: "Mínimo",
    low: "Bajo",
    medium: "Medio",
    high: "Alto",
    xhigh: "Muy alto",
    max: "Máximo",
    none: "Sin razonamiento",
  })[v] || v?.charAt(0).toUpperCase() + v?.slice(1);
export function ModelPicker({ status, change, refresh, disabled = false }) {
  const current = status.models?.find((m) => m.id === status.model);
  if (!current) return null;
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <button
          type="button"
          className="modelLink"
          aria-label={[
            "Modelo y razonamiento",
            modelLabel(current.id),
            levelName(status.effort),
          ]
            .filter(Boolean)
            .join(", ")}
          title={current.id}
          disabled={disabled}
        >
          <ChatGPT />
          <span>{modelLabel(current.id)}</span>
          {status.effort && <small>{levelName(status.effort)}</small>}
          <ChevronDown />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        side="top"
        align="start"
        sideOffset={9}
        className="models"
      >
        <p>Modelo</p>
        {status.models.map((m) => (
          <DropdownMenuItem
            key={m.id}
            onSelect={() => {
              if (m.id !== current.id)
                change(
                  m.id,
                  m.levels.includes(status.effort) ? status.effort : m.default,
                );
            }}
          >
            <ChatGPT />
            {modelLabel(m.id)}{" "}
            {m.modes.includes("audio") && (
              <AudioLines aria-label="Admite audio" />
            )}
            {current.id === m.id && <Check className="picked" />}
          </DropdownMenuItem>
        ))}
        {status.models.length > 1 && (
          <p>Cambiar de modelo inicia un chat nuevo.</p>
        )}
        {!!current.levels.length && (
          <>
            <DropdownMenuSeparator />
            <p>Razonamiento</p>
            {current.levels.map((v) => (
              <DropdownMenuItem
                key={v}
                onSelect={() => {
                  if (v !== status.effort) change(current.id, v);
                }}
              >
                {levelName(v)}
                {v === status.effort && <Check className="picked" />}
              </DropdownMenuItem>
            ))}
          </>
        )}
        {refresh && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem onSelect={refresh}>
              <RefreshCw />
              Actualizar modelos
            </DropdownMenuItem>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
