/**
 * The Subjects pane over the Annotate canvas's upper-left corner: every subject the registry
 * declares with its color and its count on this image, the active one marked and a click making
 * another active; under the active subject each attribute it declares with its values and their
 * counts, a click choosing a value as the digits do; "Color by"; and the commands that grow the
 * registry and the image's ratings. Its body collapses to the title and scrolls inside the room
 * its container gives it.
 */

import { ChevronDown } from "lucide-react";
import { useId, useMemo, useRef, useState } from "react";

import { subjectColor } from "@/api/subjects";
import {
  AddAttribute,
  AddAttributeValue,
  AttributesRefusal,
  ImageRatings,
} from "@/components/annotate/AttributePanel";
import { ColorPickerModal } from "@/components/ColorPickerModal";
import { refusedRegistryKey, saveRegistry, SUBJECT_CONTROL_ID } from "@/lib/registrySave";
import type { ReviewItem } from "@/lib/reviewItems";
import {
  resetSubjectColorOverride,
  setSubjectColorOverride,
  useSubjectColors,
} from "@/lib/subjectColors";
import { firstAttribute, valueColor } from "@/lib/symbology";
import { useStore } from "@/store";
import { canvasOnPage } from "@/store/slices/canvas";
import { selectProjectRoot, valueTarget } from "@/store/slices/gui";
import { TOOL_ARRAY, type CanvasAnnotation, type ColorBy } from "@/store/types";

/** How many of `shapes` hold each value of `attribute`, unset under the empty key. */
function valueCounts(shapes: CanvasAnnotation[], attribute: string): Map<string, number> {
  const counts = new Map<string, number>();
  for (const shape of shapes) {
    const value = shape.attributes[attribute] ?? "";
    counts.set(value, (counts.get(value) ?? 0) + 1);
  }
  return counts;
}

/** One attribute's values as the pane lists them: "unset" first, then each declared value, each
 *  with its count on this image; the first attribute's lead with the digit that chooses them and
 *  the color they draw in. The chosen one is pressed, unset while none is. */
function AttributeValues({
  subject,
  attribute,
  values,
  first,
  counts,
  chosen,
  actsOn,
  onChoose,
}: {
  subject: string;
  attribute: string;
  values: string[];
  first: boolean;
  counts: Map<string, number>;
  chosen: string | undefined;
  actsOn: string;
  onChoose: (value: string | null) => void;
}) {
  return (
    <div role="group" aria-label={attribute} className="mt-1.5">
      <div className="px-1.5 pb-0.5 text-[12px] text-tcip-muted">{attribute}</div>
      <ul>
        {[null, ...values].map((value, i) => {
          const word = value ?? "unset";
          const count = counts.get(value ?? "") ?? 0;
          const digit = first && i < 10 ? i : null;
          const pressed = (chosen ?? null) === value;
          const lead = digit === null ? word : `${digit} ${word}`;
          return (
            <li key={word}>
              <button
                type="button"
                aria-pressed={pressed}
                aria-label={`${lead}, ${count} on this image, ${actsOn}`}
                title={value === null ? `No ${attribute} value` : value}
                onClick={() => onChoose(value)}
                className={`flex h-6 w-full items-center gap-1.5 rounded-[4px] px-1.5 text-left ${
                  pressed ? "bg-tcip-accent text-white" : "text-tcip-fg hover:bg-tcip-hover"
                }`}
              >
                {digit !== null && <kbd className="tcip-keycap">{digit}</kbd>}
                {first && (
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-xs border border-black/40"
                    style={{ background: valueColor(values, value ?? undefined) }}
                    aria-hidden
                  />
                )}
                <span className="min-w-0 flex-1 truncate">{word}</span>
                <span
                  className={`font-mono tabular-nums ${pressed ? "text-white/85" : "text-tcip-muted"}`}
                >
                  {count}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
      <div className="px-1.5 pt-0.5">
        <AddAttributeValue subject={subject} attribute={attribute} />
      </div>
    </div>
  );
}

/** The Subjects pane as the module describes it, open or collapsed as the store holds it. */
export function SubjectsPane({
  focused,
}: {
  /** The focused item, whose values a click on a value sets when it is an annotation of the
   *  active subject. */
  focused: ReviewItem | null;
}) {
  const open = useStore((s) => s.subjectsPaneOpen);
  const setOpen = useStore((s) => s.setSubjectsPaneOpen);
  const registry = useStore((s) => s.registry.subjects);
  const discovered = useStore((s) => s.registry.discovered);
  const activeSubject = useStore((s) => s.gui.active_subject);
  const setActiveSubject = useStore((s) => s.setActiveSubject);
  const dataset = useStore((s) => s.gui.dataset);
  const projectRoot = useStore(selectProjectRoot);
  const boxes = useStore((s) => canvasOnPage(s).boxes);
  const polygons = useStore((s) => canvasOnPage(s).polygons);
  const points = useStore((s) => canvasOnPage(s).points);
  const imageAnnotations = useStore((s) => canvasOnPage(s).imageAnnotations);
  const activeValues = useStore((s) => (activeSubject ? s.activeValues[activeSubject] : undefined));
  const chooseValue = useStore((s) => s.chooseValue);
  const colorBy = useStore((s) => s.colorBy);
  const setColorBy = useStore((s) => s.setColorBy);
  useSubjectColors(); // re-render on a recolor: the swatches below call subjectColor() fresh
  const [pickerSubject, setPickerSubject] = useState<string | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const bodyId = useId();

  const subjectNames = Object.keys(registry);
  const subjectCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const shape of [...boxes, ...polygons, ...points, ...imageAnnotations]) {
      counts.set(shape.subject, (counts.get(shape.subject) ?? 0) + 1);
    }
    return counts;
  }, [boxes, polygons, points, imageAnnotations]);
  const activeShapes = useMemo(
    () => [...boxes, ...polygons, ...points].filter((shape) => shape.subject === activeSubject),
    [activeSubject, boxes, polygons, points],
  );

  const attributes = Object.entries((activeSubject && registry[activeSubject]?.attributes) || {});
  const target = activeSubject ? valueTarget(focused, activeSubject) : null;
  const targetShape = target && { boxes, polygons, points }[TOOL_ARRAY[target.shape]][target.index];

  const colorAttributes = [
    ...new Set(subjectNames.map((name) => firstAttribute(registry, name)?.name)),
  ].filter((name) => name !== undefined);
  const colorChoices: { colorBy: ColorBy; text: string }[] = [
    { colorBy: "subject", text: "Subject" },
    {
      colorBy: "attribute",
      text: colorAttributes.length === 1 ? colorAttributes[0] : "Attribute value",
    },
  ];

  async function addNewSubject() {
    const found = discovered.filter((n) => !subjectNames.includes(n));
    const name = window.prompt(
      found.length
        ? `New subject (in this dataset's labels: ${found.join(", ")}):`
        : "New subject:",
    );
    const trimmed = name?.trim();
    if (!trimmed) return;
    if (subjectNames.includes(trimmed)) {
      setActiveSubject(trimmed);
      return;
    }
    const description = window.prompt(`What is one ${trimmed}? (its description)`);
    if (description === null) return;
    const previousSubject = activeSubject;
    setActiveSubject(trimmed);
    const landed = await saveRegistry(
      { ...registry, [trimmed]: { description } },
      "Could not add the subject",
      refusedRegistryKey("new subject", dataset?.dataset_root ?? ""),
    );
    if (!landed && projectRoot && dataset) setActiveSubject(previousSubject);
  }

  const activeListed = activeSubject !== null && activeSubject in registry;

  return (
    <section
      aria-labelledby={`${bodyId}-title`}
      className="pointer-events-auto flex min-h-0 w-60 flex-col rounded-md border border-tcip-border-hover bg-tcip-panel/95 shadow-lg backdrop-blur-sm"
    >
      <h2 id={`${bodyId}-title`} className="m-0">
        <button
          type="button"
          id={open ? undefined : SUBJECT_CONTROL_ID}
          aria-expanded={open}
          aria-controls={bodyId}
          onClick={() => setOpen(!open)}
          className="flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-1.5 font-semibold text-tcip-fg hover:bg-tcip-hover"
        >
          Subjects
          <ChevronDown
            className={`tcip-icon text-tcip-muted transition-transform ${open ? "" : "-rotate-90"}`}
            aria-hidden
          />
        </button>
      </h2>
      {open && (
        <div
          id={bodyId}
          ref={bodyRef}
          tabIndex={-1}
          data-testid="subject-attributes"
          className="min-h-0 overflow-y-auto border-t border-tcip-border px-1.5 pt-1.5 pb-2 outline-none"
        >
          <AttributesRefusal afterDismiss={() => bodyRef.current?.focus()} />
          {colorAttributes.length > 0 && (
            <div role="group" aria-label="Color by" className="mb-1.5 flex items-center gap-2 px-1">
              <span className="text-[12px] text-tcip-muted">Color by</span>
              <div className="inline-flex min-w-0 gap-0.5 rounded border border-tcip-border bg-tcip-bg p-0.5">
                {colorChoices.map((choice) => (
                  <button
                    key={choice.colorBy}
                    type="button"
                    aria-pressed={colorBy === choice.colorBy}
                    onClick={() => setColorBy(choice.colorBy)}
                    className={`truncate rounded-[3px] px-1.5 py-px text-[12px] font-semibold ${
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
          <ul aria-label="Subjects">
            {subjectNames.map((name) => {
              const active = name === activeSubject;
              const count = subjectCounts.get(name) ?? 0;
              return (
                <li
                  key={name}
                  className={
                    active ? "my-1 rounded-[5px] bg-tcip-bg/70 pb-1.5 ring-1 ring-tcip-border" : ""
                  }
                >
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => setPickerSubject(name)}
                      aria-label={`Change ${name} color`}
                      title="Change color"
                      className="grid h-6 w-6 shrink-0 place-items-center rounded-[4px] hover:bg-tcip-hover"
                    >
                      <span
                        className="h-3 w-3 rounded-xs border border-black/40"
                        style={{ background: subjectColor(name) }}
                        aria-hidden
                      />
                    </button>
                    <button
                      type="button"
                      id={active ? SUBJECT_CONTROL_ID : undefined}
                      aria-pressed={active}
                      aria-label={`${name}, ${count} on this image`}
                      onClick={() => setActiveSubject(name)}
                      className={`flex h-6 min-w-0 flex-1 items-center gap-2 rounded-[4px] pr-1.5 text-left hover:bg-tcip-hover ${
                        active ? "font-semibold text-tcip-fg" : "text-tcip-fg/85"
                      }`}
                    >
                      <span className="min-w-0 flex-1 truncate">{name}</span>
                      <span className="font-mono tabular-nums text-tcip-muted">{count}</span>
                    </button>
                  </div>
                  {active && (
                    <div className="pr-1 pl-7">
                      {attributes.map(([attribute, def], i) => (
                        <AttributeValues
                          key={attribute}
                          subject={name}
                          attribute={attribute}
                          values={def.values}
                          first={i === 0}
                          counts={valueCounts(activeShapes, attribute)}
                          chosen={
                            target ? targetShape?.attributes[attribute] : activeValues?.[attribute]
                          }
                          actsOn={
                            target
                              ? `${attribute} of the selected shape`
                              : `${attribute} new boxes take`
                          }
                          onChoose={(value) => chooseValue(target, name, attribute, value)}
                        />
                      ))}
                      <div className="mt-1.5 px-1.5">
                        <AddAttribute subject={name} />
                      </div>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
          <div className="mt-2 border-t border-tcip-border px-1 pt-2">
            <button
              type="button"
              id={activeListed ? undefined : SUBJECT_CONTROL_ID}
              onClick={() => void addNewSubject()}
              className="text-tcip-accent hover:underline"
            >
              New subject
            </button>
          </div>
          <div className="mt-3 px-1">
            <ImageRatings />
          </div>
        </div>
      )}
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
    </section>
  );
}
