import { useState } from "react";

import type { AttrType, AttributeDef } from "@/api/subjects";
import { ATTR_TYPES, type RegistrySubjects } from "@/api/types.generated";
import { AddValue, ValueChips } from "@/components/annotate/ValueChips";
import { CommandButton } from "@/components/MenuButton";
import { NotificationItem } from "@/components/Notifications";
import { refusedRegistryKey, saveRegistry } from "@/lib/registrySave";
import { valueColor } from "@/lib/symbology";
import { useStore } from "@/store";
import { canvasOnPage } from "@/store/slices/canvas";
import { valueChosen } from "@/store/slices/gui";

/** One attribute's choices: "unset" first, then each of `values`, the `chosen` one pressed (unset
 *  while none is), a click answering the value, null for unset. Each choice shows its value's color
 *  unless `swatches` is false, leads with the digit key that chooses it (0 for unset, then the first
 *  nine values) while `digits`, and ends with how many shapes hold it while `counts` gives them,
 *  unset under the empty key. Its accessible name begins with its visible text and names `actsOn`.
 *  `listed` lays the choices out as full-width rows under the attribute's name, else as one
 *  wrapping row beside it. */
export function ValueButtons({
  attribute,
  values,
  chosen,
  actsOn,
  onChoose,
  digits = false,
  swatches = true,
  counts,
  listed = false,
}: {
  attribute: string;
  values: string[];
  chosen: string | undefined;
  actsOn: string;
  onChoose: (value: string | null) => void;
  digits?: boolean;
  swatches?: boolean;
  counts?: ReadonlyMap<string, number>;
  listed?: boolean;
}) {
  const choices = [null, ...values].map((value, i) => {
    const word = value ?? "unset";
    const digit = digits && i < 10 ? i : null;
    const count = counts && (counts.get(value ?? "") ?? 0);
    const pressed = (chosen ?? null) === value;
    const lead = digit === null ? word : `${digit} ${word}`;
    const name = [lead, count === undefined ? null : `${count} on this image`, actsOn]
      .filter((part) => part !== null)
      .join(", ");
    const button = (
      <button
        key={word}
        type="button"
        aria-pressed={pressed}
        aria-label={name}
        title={value === null ? `No ${attribute} value` : value}
        onClick={() => onChoose(value)}
        className={
          listed
            ? `flex h-6 w-full items-center gap-1.5 rounded-[4px] px-1.5 text-left ${
                pressed ? "bg-tcip-accent text-white" : "text-tcip-fg hover:bg-tcip-hover"
              }`
            : `flex h-6 items-center gap-1.5 rounded-[4px] px-2 font-semibold ${
                pressed ? "bg-tcip-accent text-white" : "text-tcip-muted hover:text-tcip-fg"
              }`
        }
      >
        {digit !== null && <kbd className="tcip-keycap">{digit}</kbd>}
        {swatches && (
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-xs border border-black/40"
            style={{ background: valueColor(values, value ?? undefined) }}
            aria-hidden
          />
        )}
        {listed ? <span className="min-w-0 flex-1 truncate">{word}</span> : word}
        {count !== undefined && (
          <span
            className={`font-mono tabular-nums ${pressed ? "text-white/85" : "text-tcip-muted"}`}
          >
            {count}
          </span>
        )}
      </button>
    );
    return listed ? <li key={word}>{button}</li> : button;
  });
  return listed ? (
    <div role="group" aria-label={attribute}>
      <div className="px-1.5 pb-0.5 text-[12px] text-tcip-muted">{attribute}</div>
      <ul>{choices}</ul>
    </div>
  ) : (
    <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={attribute}>
      <span className="truncate text-tcip-muted" title={attribute}>
        {attribute}
      </span>
      <div className="inline-flex flex-wrap gap-0.5 rounded border border-tcip-border bg-tcip-bg p-0.5">
        {choices}
      </div>
    </div>
  );
}

/** The key a refused attribute or value save over the open dataset's registry stands on. */
function useRefusedAttributesKey(): string {
  const datasetRoot = useStore((s) => s.gui.dataset?.dataset_root);
  return refusedRegistryKey("attributes", datasetRoot ?? "");
}

/** Save `next` as the open dataset's registry, a refusal standing on `refusedKey`. */
function saveGrownRegistry(next: RegistrySubjects, refusedKey: string) {
  void saveRegistry(next, "Could not update the attributes", refusedKey);
}

/** A refused attribute or value save over the open dataset's registry, shown in place until the
 *  next such save lands; `afterDismiss` runs once the person dismisses it. */
export function AttributesRefusal({ afterDismiss }: { afterDismiss: () => void }) {
  const refusedKey = useRefusedAttributesKey();
  return (
    <div className="mb-1.5 empty:hidden">
      <NotificationItem placement="in place" entryKey={refusedKey} afterDismiss={afterDismiss} />
    </div>
  );
}

/** The `+ value` command of `subject`'s declared `attribute`: each value entered is declared as a
 *  further value, saved as the open dataset's registry; one it already declares changes nothing. */
export function AddAttributeValue({ subject, attribute }: { subject: string; attribute: string }) {
  const registry = useStore((s) => s.registry.subjects);
  const refusedKey = useRefusedAttributesKey();
  function add(value: string) {
    const current = registry[subject];
    const def = current?.attributes?.[attribute];
    if (!def || def.values.includes(value)) return;
    saveGrownRegistry(
      {
        ...registry,
        [subject]: {
          ...current,
          attributes: {
            ...current.attributes,
            [attribute]: { ...def, values: [...def.values, value] },
          },
        },
      },
      refusedKey,
    );
  }
  return <AddValue attr={attribute} onAdd={add} />;
}

/** The "Add attribute" command of `subject`: a draft of the attribute's name, its kind and its
 *  values, each value entered by Enter and the one still in the box included, declared on Add. A
 *  name the subject already declares is refused in place and nothing is saved. */
export function AddAttribute({ subject }: { subject: string }) {
  const registry = useStore((s) => s.registry.subjects);
  const refusedKey = useRefusedAttributesKey();
  const [adding, setAdding] = useState(false);
  const [attrName, setAttrName] = useState("");
  const [attrType, setAttrType] = useState<AttrType>(ATTR_TYPES[0]);
  const [attrValues, setAttrValues] = useState<string[]>([]);
  const [valueDraft, setValueDraft] = useState("");
  const [attrNameError, setAttrNameError] = useState<string | null>(null);
  const draftValues = [
    ...attrValues,
    ...(valueDraft.trim() && !attrValues.includes(valueDraft.trim()) ? [valueDraft.trim()] : []),
  ];

  function reset() {
    setAdding(false);
    setAttrName("");
    setAttrType(ATTR_TYPES[0]);
    setAttrValues([]);
    setValueDraft("");
    setAttrNameError(null);
  }

  function submit() {
    const current = registry[subject];
    const name = attrName.trim();
    if (!current || !name || draftValues.length === 0) return;
    if (current.attributes?.[name]) {
      setAttrNameError(`${name} is already declared.`);
      return;
    }
    const attrDef: AttributeDef = { type: attrType, values: draftValues };
    saveGrownRegistry(
      {
        ...registry,
        [subject]: { ...current, attributes: { ...(current.attributes ?? {}), [name]: attrDef } },
      },
      refusedKey,
    );
    reset();
  }

  if (!(subject in registry)) return null;
  return (
    <div>
      <button
        type="button"
        aria-expanded={adding}
        className="text-tcip-accent hover:underline"
        onClick={() => (adding ? reset() : setAdding(true))}
      >
        Add attribute
      </button>
      {adding && (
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
              if (e.key === "Enter") {
                setAttrValues(draftValues);
                setValueDraft("");
              }
            }}
          />
          <div className="flex gap-2">
            <CommandButton
              className="tcip-btn-primary flex-1"
              disabledReason={
                attrName.trim() && draftValues.length > 0
                  ? null
                  : "Name the attribute and give it at least one value"
              }
              onClick={submit}
            >
              Add
            </CommandButton>
            <button type="button" className="tcip-btn flex-1" onClick={reset}>
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

/** The image-level ratings that ride in the label document with no shape, each with its
 *  subject's attribute values and a remove control, and the command adding one of the active
 *  subject, disabled while none is active. */
export function ImageRatings() {
  const activeSubject = useStore((s) => s.gui.active_subject);
  const registry = useStore((s) => s.registry.subjects);
  const imageAnnotations = useStore((s) => canvasOnPage(s).imageAnnotations);
  const add = useStore((s) => s.add);
  const update = useStore((s) => s.update);
  const remove = useStore((s) => s.remove);
  return (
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
      <CommandButton
        className="tcip-btn w-full"
        disabledReason={activeSubject ? null : "Choose a subject first"}
        onClick={() =>
          activeSubject && add("imageAnnotations", { subject: activeSubject, attributes: {} })
        }
      >
        Add rating
      </CommandButton>
    </div>
  );
}
