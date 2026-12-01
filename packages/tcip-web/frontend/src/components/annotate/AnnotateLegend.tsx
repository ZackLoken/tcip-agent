import { useState } from "react";

import { subjectColor } from "@/api/subjects";
import { ColorPickerModal } from "@/components/ColorPickerModal";
import {
  resetSubjectColorOverride,
  setSubjectColorOverride,
  useSubjectColors,
} from "@/lib/subjectColors";
import { CASING, coloringAttribute, FOCUS_HALO, legendRows, type LegendRow } from "@/lib/symbology";
import { useStore } from "@/store";
import type { ColorBy } from "@/store/types";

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
 *  by toggling the Legend button. Where a subject declares an attribute it opens on "Color by",
 *  which switches the outlines between subject and attribute value. Its rows come from the
 *  symbology's own constants: each attribute value colored by, then the review statuses while
 *  proposals are shown, else the dataset's other subjects (a subject row opens this browser's
 *  color picker), then the line styles and the focus halo. */
export function AnnotateLegend({ reviewing }: { reviewing: boolean }) {
  const registry = useStore((s) => s.registry.subjects);
  const colorBy = useStore((s) => s.colorBy);
  const setColorBy = useStore((s) => s.setColorBy);
  useSubjectColors(); // re-render on a recolor so the swatches below never show a stale color
  const [pickerSubject, setPickerSubject] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const panelId = "annotate-legend-panel";
  const rows = legendRows(registry, reviewing, colorBy);
  const attributes = [
    ...new Set(Object.keys(registry).map((name) => coloringAttribute(registry, name)?.name)),
  ].filter((name) => name !== undefined);
  const choices: { colorBy: ColorBy; text: string }[] = [
    { colorBy: "subject", text: "Subject" },
    { colorBy: "attribute", text: attributes.length === 1 ? attributes[0] : "Attribute value" },
  ];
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
        {attributes.length > 0 && (
          <div role="radiogroup" aria-label="Color by" className="mb-3 flex items-center gap-2">
            <span className="text-tcip-muted">Color by</span>
            <div className="inline-flex gap-0.5 rounded border border-tcip-border bg-tcip-bg p-0.5">
              {choices.map((choice) => (
                <button
                  key={choice.colorBy}
                  type="button"
                  role="radio"
                  aria-checked={colorBy === choice.colorBy}
                  onClick={() => setColorBy(choice.colorBy)}
                  className={`rounded-[4px] px-2 py-0.5 font-semibold transition-colors ${
                    colorBy === choice.colorBy
                      ? "bg-tcip-accent text-white"
                      : "text-tcip-muted hover:text-tcip-fg"
                  }`}
                >
                  {choice.text}
                </button>
              ))}
            </div>
          </div>
        )}
        <ul className="space-y-1.5">
          {rows.map((row) =>
            row.subject ? (
              <li key={row.text}>
                <button
                  type="button"
                  onClick={() => setPickerSubject(row.subject!)}
                  title="Change color"
                  className="flex w-full items-center gap-2.5 rounded hover:bg-tcip-hover"
                >
                  <Swatch row={row} />
                  <span className="text-tcip-fg">{row.text}</span>
                </button>
              </li>
            ) : (
              <li key={row.text} className="flex items-center gap-2.5">
                <Swatch row={row} />
                <span className={row.color === "currentColor" ? "text-tcip-muted" : "text-tcip-fg"}>
                  {row.text}
                </span>
              </li>
            ),
          )}
        </ul>
      </div>
      {pickerSubject && (
        <ColorPickerModal
          title={`${pickerSubject} color`}
          initialColor={subjectColor(pickerSubject)}
          onSubmit={(hex) => {
            setSubjectColorOverride(pickerSubject, hex);
            setPickerSubject(null);
          }}
          onReset={() => {
            resetSubjectColorOverride(pickerSubject);
            setPickerSubject(null);
          }}
          onCancel={() => setPickerSubject(null)}
        />
      )}
    </div>
  );
}
