import { Minus } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { CASING, legendRows, type LegendRow } from "@/lib/symbology";

/** One row's swatch, drawn with the row's own color and line style on its casing. */
function Swatch({ row }: { row: LegendRow }) {
  const casing = `0 0 0 1px color-mix(in srgb, ${CASING.color} ${CASING.opacity * 100}%, transparent)`;
  return (
    <span
      aria-hidden
      className={`inline-block h-[13px] w-[18px] shrink-0 rounded-[2px] border-[2.5px] ${
        row.style === "dotted" ? "border-dashed" : ""
      }`}
      style={{ borderColor: row.color, boxShadow: casing }}
    />
  );
}

/** The legend, anchored lower-left of the canvas: its button opens it, the keyboard going to its
 *  minimize control, and that control or a press elsewhere in the canvas's column closes it to the
 *  button again. Each row is a name beside the swatch the canvas draws it with (`legendRows`). */
export function AnnotateLegend(props: Parameters<typeof legendRows>[0]) {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const minimize = useRef<HTMLButtonElement>(null);
  const root = useRef<HTMLDivElement>(null);
  const panelId = "annotate-legend-panel";

  useEffect(() => {
    if (!open) return;
    minimize.current?.focus();
    const onPress = (e: PointerEvent) => {
      const legend = root.current;
      const column = legend?.parentElement;
      if (!(e.target instanceof Node) || !legend || !column) return;
      if (column.contains(e.target) && !legend.contains(e.target)) setOpen(false);
    };
    document.addEventListener("pointerdown", onPress, true);
    return () => document.removeEventListener("pointerdown", onPress, true);
  }, [open]);

  const rows = legendRows(props);
  return (
    <div ref={root} className="absolute bottom-3 left-3 z-20">
      {open ? (
        <section
          id={panelId}
          aria-labelledby={`${panelId}-title`}
          className="w-max min-w-[8rem] whitespace-nowrap rounded-md border border-tcip-border-hover bg-tcip-panel p-3 shadow-lg"
        >
          <div className="mb-2 flex items-center gap-3">
            <h4 id={`${panelId}-title`} className="font-semibold text-tcip-fg">
              Legend
            </h4>
            <button
              ref={minimize}
              type="button"
              aria-label="Minimize legend"
              title="Minimize legend"
              onClick={() => {
                setOpen(false);
                requestAnimationFrame(() => button.current?.focus());
              }}
              className="ml-auto grid h-6 w-6 place-items-center rounded text-tcip-muted hover:bg-tcip-hover hover:text-tcip-fg focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-tcip-accent/70"
            >
              <Minus aria-hidden className="tcip-icon" />
            </button>
          </div>
          {rows.length ? (
            <ul className="space-y-1.5">
              {rows.map((row) => (
                <li key={`${row.style} ${row.text}`} className="flex items-center gap-2.5">
                  <Swatch row={row} />
                  <span className="text-tcip-fg">{row.text}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-tcip-muted">No layer is drawn.</p>
          )}
        </section>
      ) : (
        <button
          ref={button}
          type="button"
          aria-expanded={false}
          onClick={() => setOpen(true)}
          className="flex items-center gap-1.5 rounded-full border border-tcip-border bg-tcip-panel/90 px-2.5 py-1 text-tcip-muted backdrop-blur-sm hover:border-tcip-border-hover hover:text-tcip-fg focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-tcip-accent/70"
        >
          Legend
        </button>
      )}
    </div>
  );
}
