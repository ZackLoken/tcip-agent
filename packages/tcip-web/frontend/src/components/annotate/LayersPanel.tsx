/**
 * The Layers pane's content on the Annotate tab: every subject the registry declares as one row,
 * with a box showing or hiding its shapes, its color, its name and its count on this image, a
 * click on the name making it active; under the active subject each attribute it declares with
 * its values, their digit keys and counts, a click choosing a value as the digits do; the image's
 * flags and the review source drawn as rows of their own, each with its box; "Color by"; and the
 * command declaring a new subject. What the boxes hide is this page's alone.
 */

import { useMemo, useRef, useState } from "react";

import { subjectColor } from "@/api/subjects";
import {
  AddAttribute,
  AddAttributeValue,
  AttributesRefusal,
  ValueButtons,
} from "@/components/annotate/AttributePanel";
import { ColorPickerModal } from "@/components/ColorPickerModal";
import { NotificationItem } from "@/components/Notifications";
import { refusedRegistryKey, saveRegistry, SUBJECT_CONTROL_ID } from "@/lib/registrySave";
import type { ReviewItem } from "@/lib/reviewItems";
import {
  resetSubjectColorOverride,
  setSubjectColorOverride,
  useSubjectColors,
} from "@/lib/subjectColors";
import { CASING, firstAttribute, FLAG_MARK } from "@/lib/symbology";
import { useStore } from "@/store";
import { canvasOnPage } from "@/store/slices/canvas";
import { selectProjectRoot, valueTarget } from "@/store/slices/gui";
import { type CanvasAnnotation, type ColorBy, TOOL_ARRAY } from "@/store/types";

/** How many of `shapes` hold each value of `attribute`, unset under the empty key. */
function valueCounts(shapes: CanvasAnnotation[], attribute: string): Map<string, number> {
  const counts = new Map<string, number>();
  for (const shape of shapes) {
    const value = shape.attributes[attribute] ?? "";
    counts.set(value, (counts.get(value) ?? 0) + 1);
  }
  return counts;
}

/** One layer's row: its visibility box named `Show <name>`, its swatch, its name and its count. */
function LayerRow({
  name,
  shown,
  onShown,
  swatch,
  count,
  children,
}: {
  name: string;
  shown: boolean;
  onShown: (shown: boolean) => void;
  swatch: React.ReactNode;
  count: number;
  /** The name's own control, when the name is one; the name as text otherwise. */
  children?: React.ReactNode;
}) {
  return (
    <div className="flex h-7 items-center gap-1.5 pr-1.5">
      <input
        type="checkbox"
        aria-label={`Show ${name}`}
        checked={shown}
        onChange={(e) => onShown(e.target.checked)}
        className="ml-1 shrink-0"
      />
      {swatch}
      {children ?? <span className="min-w-0 flex-1 truncate text-tcip-fg">{name}</span>}
      <span className="font-mono tabular-nums text-tcip-muted">{count}</span>
    </div>
  );
}

/** The Layers pane's content as the module describes it. */
export function LayersPanel({
  focused,
  source,
}: {
  /** The focused item, whose values a click on a value sets when it is an annotation of the
   *  active subject. */
  focused: ReviewItem | null;
  /** The review source chosen, its name and how many of its proposals this image holds; null
   *  while none is chosen. */
  source: { name: string; count: number } | null;
}) {
  const registry = useStore((s) => s.registry.subjects);
  const discovered = useStore((s) => s.registry.discovered);
  const activeSubject = useStore((s) => s.gui.active_subject);
  const setActiveSubject = useStore((s) => s.setActiveSubject);
  const dataset = useStore((s) => s.gui.dataset);
  const projectRoot = useStore(selectProjectRoot);
  const boxes = useStore((s) => canvasOnPage(s).boxes);
  const polygons = useStore((s) => canvasOnPage(s).polygons);
  const points = useStore((s) => canvasOnPage(s).points);
  const flags = useStore((s) => canvasOnPage(s).flags);
  const activeValues = useStore((s) => (activeSubject ? s.activeValues[activeSubject] : undefined));
  const chooseValue = useStore((s) => s.chooseValue);
  const colorBy = useStore((s) => s.colorBy);
  const setColorBy = useStore((s) => s.setColorBy);
  const layers = useStore((s) => s.annotateUi.layers);
  const setLayers = useStore((s) => s.setLayers);
  const setFocus = useStore((s) => s.setFocus);
  useSubjectColors(); // re-render on a recolor: the swatches below call subjectColor() fresh
  const [pickerSubject, setPickerSubject] = useState<string | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);

  const subjectNames = Object.keys(registry);
  const subjectCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const shape of [...boxes, ...polygons, ...points]) {
      counts.set(shape.subject, (counts.get(shape.subject) ?? 0) + 1);
    }
    return counts;
  }, [boxes, polygons, points]);
  const activeShapes = useMemo(
    () => [...boxes, ...polygons, ...points].filter((shape) => shape.subject === activeSubject),
    [activeSubject, boxes, polygons, points],
  );
  const openFlags = flags.filter((f) => f.resolution === null).length;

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
  const casing = `0 0 0 1px color-mix(in srgb, ${CASING.color} ${CASING.opacity * 100}%, transparent)`;

  return (
    <div
      ref={bodyRef}
      tabIndex={-1}
      data-testid="subject-attributes"
      className="px-1.5 pt-1.5 pb-2 text-[13px] outline-none"
    >
      <AttributesRefusal afterDismiss={() => bodyRef.current?.focus()} />
      <div className="empty:hidden">
        <NotificationItem
          placement="in place"
          entryKey={refusedRegistryKey("new subject", dataset?.dataset_root ?? "")}
          afterDismiss={() => document.getElementById(SUBJECT_CONTROL_ID)?.focus()}
        />
      </div>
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
      <ul aria-label="Layers">
        {subjectNames.map((name) => {
          const active = name === activeSubject;
          const count = subjectCounts.get(name) ?? 0;
          return (
            <li key={name} className={active ? "rounded-[5px] bg-tcip-bg/70 pb-1.5" : ""}>
              <LayerRow
                name={name}
                shown={!layers.hiddenSubjects.includes(name)}
                onShown={(shown) => {
                  setLayers({
                    hiddenSubjects: shown
                      ? layers.hiddenSubjects.filter((s) => s !== name)
                      : [...layers.hiddenSubjects, name],
                  });
                  // A hidden shape is no longer selected, so no key acts on it unseen.
                  if (
                    !shown &&
                    focused?.kind === "annotation" &&
                    focused.annotation.subject === name
                  )
                    setFocus(null);
                }}
                count={count}
                swatch={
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
                }
              >
                <button
                  type="button"
                  id={active ? SUBJECT_CONTROL_ID : undefined}
                  aria-pressed={active}
                  aria-label={`${name}, ${count} on this image`}
                  onClick={() => setActiveSubject(name)}
                  className={`flex h-6 min-w-0 flex-1 items-center rounded-[4px] px-1 text-left hover:bg-tcip-hover ${
                    active ? "font-semibold text-tcip-fg" : "text-tcip-fg/85"
                  }`}
                >
                  <span className="min-w-0 flex-1 truncate">{name}</span>
                </button>
              </LayerRow>
              {active && (
                <div className="pr-1 pl-12">
                  {attributes.map(([attribute, def], i) => (
                    <div key={attribute} className="mt-1.5">
                      <ValueButtons
                        listed
                        attribute={attribute}
                        values={def.values}
                        digits={i === 0}
                        swatches={i === 0}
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
                      <div className="px-1.5 pt-0.5">
                        <AddAttributeValue subject={name} attribute={attribute} />
                      </div>
                    </div>
                  ))}
                  <div className="mt-1.5 px-1.5">
                    <AddAttribute subject={name} />
                  </div>
                </div>
              )}
            </li>
          );
        })}
        <li>
          <LayerRow
            name="Flags"
            shown={layers.flags}
            onShown={(shown) => setLayers({ flags: shown })}
            count={openFlags}
            swatch={
              <span
                aria-hidden
                className="grid h-6 w-6 shrink-0 place-items-center"
                style={{ color: FLAG_MARK.color }}
              >
                {FLAG_MARK.glyph}
              </span>
            }
          />
        </li>
        {source && (
          <li>
            <LayerRow
              name={source.name}
              shown={layers.source}
              onShown={(shown) => setLayers({ source: shown })}
              count={source.count}
              swatch={
                <span aria-hidden className="grid h-6 w-6 shrink-0 place-items-center">
                  <span
                    className="h-3 w-3 rounded-xs border-2 border-dashed border-tcip-fg"
                    style={{ boxShadow: casing }}
                  />
                </span>
              }
            />
          </li>
        )}
      </ul>
      {subjectNames.length === 0 && (
        <p className="px-1 py-1 text-tcip-muted">
          No subject is declared yet. A subject declared here lists with its count on each image.
        </p>
      )}
      <div className="mt-2 px-1">
        <button
          type="button"
          id={activeListed ? undefined : SUBJECT_CONTROL_ID}
          onClick={() => void addNewSubject()}
          className="text-tcip-accent hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-tcip-accent/70"
        >
          New subject
        </button>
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
