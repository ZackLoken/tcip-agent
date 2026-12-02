import { useState } from "react";

import { CASING, FOCUS_HALO, legendRows, type LegendRow } from "@/lib/symbology";

/** One row's swatch, drawn with the row's own color and line style on its casing, haloed for the
 *  focus row. */
function Swatch({ row }: { row: LegendRow }) {
  const casing = `0 0 0 1px color-mix(in srgb, ${CASING.color} ${CASING.opacity * 100}%, transparent)`;
  const halo = `0 0 0 ${FOCUS_HALO.widthFactor}px color-mix(in srgb, ${FOCUS_HALO.color} ${FOCUS_HALO.opacity * 100}%, transparent)`;
  return (
    <span
      className={`inline-block h-[13px] w-[18px] shrink-0 rounded-[2px] border-[2.5px] ${
        row.style === "dotted" ? "border-dashed" : ""
      }`}
      style={{
        borderColor: row.color,
        boxShadow: row.halo ? `${casing}, ${halo}` : casing,
      }}
    />
  );
}

/** Legend, anchored lower-left of the canvas: reveals on hover, on keyboard focus within it, or
 *  by toggling the Legend button. Its rows come from the symbology's own constants: the match
 *  types while proposals or predictions are drawn, then the line styles and the focus halo. */
export function AnnotateLegend({ reviewing }: { reviewing: boolean }) {
  const [open, setOpen] = useState(false);
  const panelId = "annotate-legend-panel";
  return (
    <div className="group absolute bottom-3 left-3 z-20">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-1.5 rounded-full border border-tcip-border bg-tcip-panel/90 px-2.5 py-1 text-tcip-muted backdrop-blur-sm hover:border-tcip-border-hover hover:text-tcip-fg"
      >
        Legend
      </button>
      <div
        id={panelId}
        className={
          "absolute bottom-full left-0 mb-2 w-max min-w-[8rem] translate-y-1 whitespace-nowrap rounded-md border border-tcip-border-hover bg-tcip-panel p-3 shadow-lg transition-all group-hover:pointer-events-auto group-hover:translate-y-0 group-hover:opacity-100 group-focus-within:pointer-events-auto group-focus-within:translate-y-0 group-focus-within:opacity-100 " +
          (open ? "pointer-events-auto translate-y-0 opacity-100" : "pointer-events-none opacity-0")
        }
      >
        <h4 className="mb-2 font-semibold text-tcip-fg">Legend</h4>
        <ul className="space-y-1.5">
          {legendRows(reviewing).map((row) => (
            <li key={row.text} className="flex items-center gap-2.5">
              <Swatch row={row} />
              <span className={row.color === "currentColor" ? "text-tcip-muted" : "text-tcip-fg"}>
                {row.text}
              </span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
