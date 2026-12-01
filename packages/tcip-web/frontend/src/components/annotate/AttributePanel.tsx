import { useMemo, useRef, useState } from "react";

import type { AttrType, AttributeDef } from "@/api/subjects";
import { ATTR_TYPES, type RegistrySubjects } from "@/api/types.generated";
import { AddValue, ValueChips } from "@/components/annotate/ValueChips";
import { NotificationItem } from "@/components/Notifications";
import { refusedRegistryKey, saveRegistry } from "@/lib/registrySave";
import { valueColor } from "@/lib/symbology";
import { useStore } from "@/store";
import { canvasOnPage } from "@/store/slices/canvas";
import { valueChosen } from "@/store/slices/gui";

/** One attribute's choices as a row of buttons: "unset" first, then each value in its color; with
 *  `digits` each is led by the digit key that chooses it (0 for unset, then the first nine
 *  values). The `chosen` one is pressed, unset while none is. Each button's accessible name begins
 *  with its visible text and names `actsOn`; a click answers the value, null for unset. */
export function ValueButtons({
  attribute,
  values,
  chosen,
  digits,
  actsOn,
  onChoose,
}: {
  attribute: string;
  values: string[];
  chosen: string | undefined;
  digits: boolean;
  actsOn: string;
  onChoose: (value: string | null) => void;
}) {
  const choices = [null, ...values];
  return (
    <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={attribute}>
      <span className="truncate text-tcip-muted" title={attribute}>
        {attribute}
      </span>
      <div className="inline-flex flex-wrap gap-0.5 rounded border border-tcip-border bg-tcip-bg p-0.5">
        {choices.map((value, i) => {
          const word = value ?? "unset";
          const digit = digits && i < 10 ? i : null;
          const pressed = (chosen ?? null) === value;
          return (
            <button
              key={word}
              type="button"
              aria-pressed={pressed}
              aria-label={`${digit === null ? word : `${digit} ${word}`}, ${actsOn}`}
              title={value === null ? `No ${attribute} value` : value}
              onClick={() => onChoose(value)}
              className={`flex h-6 items-center gap-1.5 rounded-[4px] px-2 font-semibold ${
                pressed ? "bg-tcip-accent text-white" : "text-tcip-muted hover:text-tcip-fg"
              }`}
            >
              <span
                className="h-2.5 w-2.5 shrink-0 rounded-xs border border-black/40"
                style={{ background: valueColor(values, value ?? undefined) }}
                aria-hidden
              />
              {digit !== null && <span className="font-mono opacity-80">{digit}</span>}
              {word}
            </button>
          );
        })}
      </div>
    </div>
  );
}

/** The lower part of the subject menu: the active subject's declared attributes with the control
 *  that declares a new one, and the image-level ratings that ride in the label document with no
 *  shape. Absent while there is no subject and no rating to show. */
export function AttributePanel() {
  const activeSubject = useStore((s) => s.gui.active_subject);
  const registry = useStore((s) => s.registry.subjects);
  const boxes = useStore((s) => canvasOnPage(s).boxes);
  const polygons = useStore((s) => canvasOnPage(s).polygons);
  const points = useStore((s) => canvasOnPage(s).points);
  const imageAnnotations = useStore((s) => canvasOnPage(s).imageAnnotations);
  const add = useStore((s) => s.add);
  const update = useStore((s) => s.update);
  const remove = useStore((s) => s.remove);
  const datasetRoot = useStore((s) => s.gui.dataset?.dataset_root);
  const panelRef = useRef<HTMLDivElement>(null);

  const refusedKey = refusedRegistryKey("attributes", datasetRoot ?? "");
  function saveGrownRegistry(next: RegistrySubjects) {
    void saveRegistry(next, "Could not update the attributes", refusedKey);
  }

  function addAttribute(subject: string, name: string, type: AttrType, values: string[]) {
    const current = registry[subject];
    if (!current) return;
    const attrDef: AttributeDef = { type, values };
    const next: RegistrySubjects = {
      ...registry,
      [subject]: { ...current, attributes: { ...(current.attributes ?? {}), [name]: attrDef } },
    };
    void saveGrownRegistry(next);
  }

  function addValue(subject: string, attrName: string, value: string) {
    const current = registry[subject];
    const def = current?.attributes?.[attrName];
    if (!def || def.values.includes(value)) return;
    const next: RegistrySubjects = {
      ...registry,
      [subject]: {
        ...current,
        attributes: {
          ...current.attributes,
          [attrName]: { ...def, values: [...def.values, value] },
        },
      },
    };
    void saveGrownRegistry(next);
  }

  const [addingAttribute, setAddingAttribute] = useState(false);
  const [attrName, setAttrName] = useState("");
  const [attrType, setAttrType] = useState<AttrType>(ATTR_TYPES[0]);
  const [attrValues, setAttrValues] = useState<string[]>([]);
  const [valueDraft, setValueDraft] = useState("");
  const [attrNameError, setAttrNameError] = useState<string | null>(null);
  // The values the draft declares: the entered ones, then the one still in the box.
  const draftValues = [
    ...attrValues,
    ...(valueDraft.trim() && !attrValues.includes(valueDraft.trim()) ? [valueDraft.trim()] : []),
  ];

  function resetAttrDraft() {
    setAddingAttribute(false);
    setAttrName("");
    setAttrType(ATTR_TYPES[0]);
    setAttrValues([]);
    setValueDraft("");
    setAttrNameError(null);
  }

  function enterDraftValue() {
    setAttrValues(draftValues);
    setValueDraft("");
  }

  function submitAttrDraft() {
    if (!activeSubject) return;
    const name = attrName.trim();
    const values = draftValues;
    if (!name || values.length === 0) return;
    if (activeAttributes[name]) {
      setAttrNameError(`${name} is already declared.`);
      return;
    }
    addAttribute(activeSubject, name, attrType, values);
    resetAttrDraft();
  }

  // The training loader excludes an image over an instance with no value for a declared
  // attribute; this reads the same gap over the loaded shapes, one line per declared attribute.
  const activeSubjectShapes = useMemo(() => {
    if (!activeSubject) return [];
    return [
      ...boxes.filter((b) => b.subject === activeSubject),
      ...polygons.filter((p) => p.subject === activeSubject),
      ...points.filter((p) => p.subject === activeSubject),
    ];
  }, [activeSubject, boxes, polygons, points]);
  const activeAttributes = activeSubject ? (registry[activeSubject]?.attributes ?? {}) : {};

  if (!activeSubject && imageAnnotations.length === 0) return null;

  return (
    <div
      ref={panelRef}
      tabIndex={-1}
      className="mt-1 border-t border-tcip-border px-2 pt-3 pb-1 text-[13px] outline-none"
      data-testid="subject-attributes"
    >
      <div className="mb-3 empty:hidden">
        <NotificationItem
          placement="in place"
          entryKey={refusedKey}
          afterDismiss={() => panelRef.current?.focus()}
        />
      </div>
      {activeSubject && (
        <div className="mb-5">
          <div className="mb-2 flex items-center justify-between">
            <span className="tcip-label">{`${activeSubject} attributes`}</span>
            {activeSubject in registry && (
              <button
                type="button"
                className="text-tcip-accent hover:underline"
                onClick={() => setAddingAttribute((o) => !o)}
              >
                Add attribute
              </button>
            )}
          </div>
          {Object.entries(activeAttributes).map(([name, def]) => {
            const unassessed = activeSubjectShapes.filter((s) => !s.attributes[name]).length;
            return (
              <div key={name} className="mb-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="w-20 shrink-0 truncate" title={name}>
                    {name}
                  </span>
                  <ValueChips values={def.values} />
                  <AddValue attr={name} onAdd={(value) => addValue(activeSubject, name, value)} />
                </div>
                <p className="text-tcip-muted">
                  {`${name}: ${unassessed} of ${activeSubjectShapes.length} ${activeSubject} shapes unset`}
                </p>
              </div>
            );
          })}
          {addingAttribute && (
            <div className="mt-2 space-y-2">
              <input
                className="tcip-input w-full"
                placeholder="Attribute"
                aria-label="attribute name"
                value={attrName}
                onChange={(e) => {
                  setAttrName(e.target.value);
                  setAttrNameError(null);
                }}
              />
              {attrNameError && <p className="tcip-problem">{attrNameError}</p>}
              <select
                className="tcip-select w-full"
                aria-label="attribute type"
                value={attrType}
                onChange={(e) => setAttrType(e.target.value as AttrType)}
              >
                {ATTR_TYPES.map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </select>
              {attrValues.length > 0 && (
                <ValueChips
                  values={attrValues}
                  onRemove={(v) => setAttrValues(attrValues.filter((w) => w !== v))}
                />
              )}
              <input
                className="tcip-input w-full"
                placeholder={attrType === "ordinal" ? "Value, lowest first" : "Value"}
                aria-label="attribute value"
                value={valueDraft}
                onChange={(e) => setValueDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") enterDraftValue();
                }}
              />
              <div className="flex gap-2">
                <button
                  type="button"
                  className="tcip-btn-primary flex-1"
                  disabled={!attrName.trim() || draftValues.length === 0}
                  onClick={submitAttrDraft}
                >
                  Add
                </button>
                <button type="button" className="tcip-btn flex-1" onClick={resetAttrDraft}>
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      <div>
        <div className="mb-2 tcip-label">Image ratings</div>
        {imageAnnotations.map((a, i) => (
          <div key={i} className="mb-2 rounded border border-tcip-border p-2">
            <div className="mb-1 flex items-center gap-1">
              <span className="font-semibold">{a.subject}</span>
              <button
                type="button"
                className="ml-auto text-tcip-muted hover:text-tcip-fg"
                title="Remove this rating"
                aria-label="Remove this rating"
                onClick={() => remove("imageAnnotations", i)}
              >
                ✕
              </button>
            </div>
            {Object.entries(registry[a.subject]?.attributes ?? {}).map(([name, def]) => (
              <div key={name} className="mb-1">
                <ValueButtons
                  attribute={name}
                  values={def.values}
                  chosen={a.attributes[name]}
                  digits={false}
                  actsOn={`${name} of the ${a.subject} rating`}
                  onChoose={(value) => {
                    const attributes = valueChosen(a.attributes, name, value);
                    if (attributes) update("imageAnnotations", i, { ...a, attributes });
                  }}
                />
              </div>
            ))}
          </div>
        ))}
        <button
          type="button"
          className="tcip-btn w-full"
          disabled={!activeSubject}
          onClick={() =>
            activeSubject && add("imageAnnotations", { subject: activeSubject, attributes: {} })
          }
        >
          Add rating
        </button>
      </div>
    </div>
  );
}
