import React, { useState } from "react";
import { Speaker } from "lucide-react";
import { Button } from "./components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
} from "./components/ui/dropdown-menu";

// Audio output, remembered by device name. Switching while playing continues there.
export function Output({ cmd }) {
  const [state, setState] = useState({ devices: [], chosen: null, volume: 1 });
  const system = state.devices.find((d) => d.default);
  const current = state.devices.some((d) => d.name === state.chosen) ? state.chosen : "";
  const label = "Salida de audio · " + (current || "predeterminada");
  return (
    <DropdownMenu
      onOpenChange={(open) => open && cmd("output").then((s) => s && setState(s))}
    >
      <DropdownMenuTrigger asChild>
        <Button size="icon-sm" variant="ghost" title={label} aria-label={label}>
          <Speaker />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" sideOffset={6} className="outputMenu">
        <DropdownMenuLabel className="themeLabel">Salida de audio</DropdownMenuLabel>
        <label className="volumeControl">
          <span>Volumen <b>{Math.round((state.volume ?? 1) * 100)} %</b></span>
          <input
            type="range"
            min="0"
            max="1"
            step="0.01"
            value={state.volume ?? 1}
            aria-label="Volumen de reproducción"
            onChange={(e) => {
              const volume = Number(e.target.value);
              setState((old) => ({ ...old, volume }));
              cmd("output", { volume }).then((s) => s && setState(s));
            }}
          />
        </label>
        <DropdownMenuRadioGroup
          value={current}
          onValueChange={(name) =>
            cmd("output", { name: name || null }).then((s) => s && setState(s))
          }
        >
          <DropdownMenuRadioItem value="" className="themeOption">
            Predeterminada del sistema{system ? " · " + system.name : ""}
          </DropdownMenuRadioItem>
          {state.devices.map((d) => (
            <DropdownMenuRadioItem key={d.name} value={d.name} className="themeOption">
              {d.name}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
