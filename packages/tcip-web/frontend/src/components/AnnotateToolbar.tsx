/**
 * Annotate-tab toolbar, three groups that break onto further lines as the work area narrows: the
 * tool mode (Point, Box, Polygon) with the
 * engine prompt; the subject picker, the active subject's attribute values as a row of buttons, the
 * Edit menu (Snap, Stream, Cut, Undo, Redo), the View menu (Labels, Proposals, Predictions), Save
 * and the band picker for a multispectral image; then the image stepper with its filter by
 * annotation status or a review queue's rank order, whose select also opens the review queue's
 * launch, the Complete control and Help.
 */

import { useMemo, useState, type ReactNode } from "react";

import { subjectColor } from "@/api/subjects";
import { AttributePanel, ValueButtons } from "@/components/annotate/AttributePanel";
import { EnginePrompt } from "@/components/annotate/EnginePrompt";
import { ReviewQueueLaunch } from "@/components/annotate/ReviewQueueLaunch";
import { BandPicker } from "@/components/BandPicker";
import { Stepper } from "@/components/Stepper";
import { unended } from "@/hooks/jobPoll";
import { useImageNav } from "@/hooks/useImageNav";
import { useReviewQueuePoll } from "@/hooks/useReviewQueue";
import { ANNOTATE_KEYS } from "@/lib/annotateKeys";
import { showsBandPicker, type BandChoice } from "@/lib/bandSelection";
import {
  filteredIndices,
  IMAGE_FILTER_WORDS,
  IMAGE_FILTERS,
  type ImageFilter,
} from "@/lib/imageFilter";
import { currentImage } from "@/lib/paths";
import { refusedRegistryKey, saveRegistry, SUBJECT_CONTROL_ID } from "@/lib/registrySave";
import type { ReviewItem } from "@/lib/reviewItems";
import { useSubjectColors } from "@/lib/subjectColors";
import { firstAttribute } from "@/lib/symbology";
import { useStore } from "@/store";
import { canvasOnPage, labelsRefusal } from "@/store/slices/canvas";
import { selectProjectRoot, valueTarget } from "@/store/slices/gui";
import { isFinished, TOOL_ARRAY, type AnnotateView, type SubjectState } from "@/store/types";

/** A button that drops a menu beneath itself; the menu closes on any click outside it. */
function MenuButton({
  label,
  pressed,
  children,
}: {
  label: string;
  pressed?: boolean;
  children: (close: () => void) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className={`flex h-[30px] items-center gap-2 rounded border px-2.5 font-semibold transition-colors ${
          open || pressed
            ? "border-tcip-border bg-tcip-hover text-tcip-fg"
            : "border-tcip-border bg-tcip-bg text-tcip-muted hover:border-tcip-border-hover hover:text-tcip-fg"
        }`}
      >
        {label}
      </button>
      {open && (
        <>
          <div role="presentation" className="fixed inset-0 z-10" onClick={() => setOpen(false)} />
          <div
            role="menu"
            className="absolute left-0 top-full z-20 mt-1 min-w-44 rounded-md border border-tcip-border bg-tcip-panel py-1 shadow-lg"
          >
            {children(() => setOpen(false))}
          </div>
        </>
      )}
    </div>
  );
}

/** One menu row: a tool that stays pressed, or an action that closes the menu. */
function MenuItem({
  label,
  onClick,
  pressed,
  disabled,
  title,
}: {
  label: string;
  onClick: () => void;
  pressed?: boolean;
  disabled?: boolean;
  title?: string;
}) {
  return (
    <button
      type="button"
      role={pressed === undefined ? "menuitem" : "menuitemcheckbox"}
      aria-checked={pressed}
      onClick={onClick}
      disabled={disabled}
      title={title}
      className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-tcip-fg hover:bg-tcip-hover disabled:opacity-40 disabled:hover:bg-transparent"
    >
      {pressed !== undefined && (
        <span
          className={`h-2 w-2 rounded-full ${pressed ? "bg-tcip-accent" : "bg-tcip-border"}`}
          aria-hidden
        />
      )}
      {label}
    </button>
  );
}

const MODE_ICONS = {
  point: (
    <svg viewBox="0 0 16 16" width="13" height="13" fill="none" aria-hidden="true">
      <path
        d="M8 1.6v2.7M8 11.7v2.7M1.6 8h2.7M11.7 8h2.7"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
      <circle cx="8" cy="8" r="2" fill="currentColor" />
    </svg>
  ),
  box: (
    <svg viewBox="0 0 16 16" width="13" height="13" fill="none" aria-hidden="true">
      <rect x="2.5" y="3.5" width="11" height="9" rx="1" stroke="currentColor" strokeWidth="1.6" />
    </svg>
  ),
  polygon: (
    <svg viewBox="0 0 16 16" width="13" height="13" fill="none" aria-hidden="true">
      <path
        d="M8 2l5 3.5-2 6H5l-2-6z"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
    </svg>
  ),
} as const;

const MODE_TITLES = {
  point: "Point: click to place, drag to move, right-click to remove",
  box: "Box: drag to draw",
  polygon: "Polygon: click each vertex, double-click to close",
} as const;

/** The Images select's entry opening the review queue's launch, which is no filter. */
const RANK_QUEUE = "rank_queue";

/** A thin vertical rule between the toolbar's groups. */
function Divider() {
  return <div className="h-5 w-px shrink-0 bg-tcip-border" aria-hidden />;
}

export function AnnotateToolbar({
  onSave,
  onCancelSave,
  saveDisabled,
  dirty,
  bandChoice,
  subjectState,
  onComplete,
  proposing,
  onPhrase,
  onPropose,
  view,
  onView,
  predictionsAvailable,
  focused,
}: {
  onSave: () => void;
  /** Abandon the save in flight, which the Save button offers while one is. */
  onCancelSave: () => void;
  saveDisabled: boolean;
  dirty: boolean;
  // The image's band choice, which the band picker shows and records.
  bandChoice: BandChoice;
  // The dataset subject's state on this image as the backend serves it; null until loaded.
  subjectState: SubjectState | null;
  // Mark the dataset subject complete over the whole image (true) or withdraw its marks (false).
  onComplete: (next: boolean) => void;
  // Whether an engine call is in flight, the find by phrase, and the send of the held prompts.
  proposing: boolean;
  onPhrase: (phrase: string) => void;
  onPropose: () => void;
  // Which overlays the canvas shows beside the labels.
  view: AnnotateView;
  onView: (next: AnnotateView) => void;
  // Whether a predictions bucket is selected, so the Predictions entry has something to show.
  predictionsAvailable: boolean;
  // The focused item, whose attribute values the value row sets when it is an annotation.
  focused: ReviewItem | null;
}) {
  const dataset = useStore((s) => s.gui.dataset);
  const projectRoot = useStore(selectProjectRoot);
  const mode = useStore((s) => s.gui.mode);
  const setMode = useStore((s) => s.setMode);
  const activeSubject = useStore((s) => s.gui.active_subject);
  const setActiveSubject = useStore((s) => s.setActiveSubject);
  const registry = useStore((s) => s.registry.subjects);
  const discovered = useStore((s) => s.registry.discovered);
  const canvasBoxes = useStore((s) => canvasOnPage(s).boxes);
  const canvasPolygons = useStore((s) => canvasOnPage(s).polygons);
  const canvasPoints = useStore((s) => canvasOnPage(s).points);
  const canvasImageAnnotations = useStore((s) => canvasOnPage(s).imageAnnotations);
  const saving = useStore((s) => s.canvas.saving !== null);
  const labelsReason = useStore(labelsRefusal);
  const annotateUi = useStore((s) => s.annotateUi);
  const setImageFilter = useStore((s) => s.setImageFilter);
  const setVisible = useStore((s) => s.setVisible);
  const setSnap = useStore((s) => s.setSnap);
  const setStream = useStore((s) => s.setStream);
  const setCut = useStore((s) => s.setCut);
  const undo = useStore((s) => s.undo);
  const redo = useStore((s) => s.redo);

  const subjectNames = useMemo(() => Object.keys(registry), [registry]);
  useSubjectColors(); // re-render on a recolor: the swatches below call subjectColor() fresh

  const [subjectMenuOpen, setSubjectMenuOpen] = useState(false);

  // Counts per subject across everything on the current canvas (boxes + polygons + points + ratings).
  const subjectCounts = useMemo(() => {
    const counts = new Map<string, number>();
    const bump = (subj: string) => counts.set(subj, (counts.get(subj) ?? 0) + 1);
    for (const b of canvasBoxes) bump(b.subject);
    for (const p of canvasPolygons) bump(p.subject);
    for (const p of canvasPoints) bump(p.subject);
    for (const a of canvasImageAnnotations) bump(a.subject);
    return counts;
  }, [canvasBoxes, canvasPolygons, canvasPoints, canvasImageAnnotations]);

  const imageName = currentImage(dataset)?.name ?? null;
  const nav = useImageNav();
  const ranking = annotateUi.reviewQueue !== null && unended(annotateUi.reviewQueue.state);
  const [launching, setLaunching] = useState(false);
  useReviewQueuePoll();
  const finished = isFinished(subjectState);
  const polygonTools = mode === "polygon";

  const activeCount = activeSubject ? (subjectCounts.get(activeSubject) ?? 0) : 0;

  // The active subject's attributes, whose values the row chooses for the selected annotation of
  // that subject and for the boxes drawn next.
  const chooseValue = useStore((s) => s.chooseValue);
  const setHelpOpen = useStore((s) => s.setHelpOpen);
  const activeValues = useStore((s) => (activeSubject ? s.activeValues[activeSubject] : undefined));
  const valueAttributes = Object.entries(
    (activeSubject && registry[activeSubject]?.attributes) || {},
  );
  const digitAttribute = activeSubject ? firstAttribute(registry, activeSubject)?.name : undefined;
  const target = activeSubject ? valueTarget(focused, activeSubject) : null;
  const targetShape =
    target &&
    { boxes: canvasBoxes, polygons: canvasPolygons, points: canvasPoints }[
      TOOL_ARRAY[target.shape]
    ][target.index];

  async function addNewSubject() {
    const found = discovered.filter((n) => !subjectNames.includes(n));
    const name = window.prompt(
      found.length
        ? `New subject (in this dataset's labels: ${found.join(", ")}):`
        : "New subject:",
    );
    if (!name) return;
    const trimmed = name.trim();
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

  return (
    <div className="shrink-0 border-b border-tcip-border bg-tcip-panel">
      <div className="min-h-topbar flex flex-wrap items-center gap-x-3 gap-y-1.5 px-3 py-1">
        <div
          className="inline-flex flex-wrap gap-0.5 rounded border border-tcip-border bg-tcip-bg p-0.5"
          role="group"
          aria-label="Tool"
        >
          {(["point", "box", "polygon"] as const).map((tool) => (
            <button
              key={tool}
              aria-pressed={mode === tool}
              onClick={() => setMode(tool)}
              title={MODE_TITLES[tool]}
              className={`flex h-7 items-center gap-1.5 rounded-[4px] px-2.5 font-semibold transition-colors ${
                mode === tool ? "bg-tcip-accent text-white" : "text-tcip-muted hover:text-tcip-fg"
              }`}
            >
              {MODE_ICONS[tool]}
              {tool.charAt(0).toUpperCase() + tool.slice(1)}
            </button>
          ))}
        </div>

        <EnginePrompt proposing={proposing} onPhrase={onPhrase} onPropose={onPropose} />

        <div className="flex min-w-0 items-center gap-3">
          <Divider />

          {/* Subject picker */}
          <div className="relative min-w-0">
            <button
              id={SUBJECT_CONTROL_ID}
              type="button"
              onClick={() => setSubjectMenuOpen((o) => !o)}
              aria-expanded={subjectMenuOpen}
              className="flex h-[30px] max-w-full items-center gap-2 rounded border border-tcip-border bg-tcip-bg px-2.5 text-tcip-fg hover:border-tcip-border-hover"
            >
              <span
                className="h-2.5 w-2.5 shrink-0 rounded-xs"
                style={{ background: activeSubject ? subjectColor(activeSubject) : "#666" }}
                aria-hidden
              />
              <span className="truncate font-semibold" title={activeSubject ?? undefined}>
                {activeSubject ?? "select subject"}
              </span>
              <span className="shrink-0 font-mono text-tcip-muted">({activeCount})</span>
              <svg
                viewBox="0 0 10 10"
                width="9"
                height="9"
                fill="none"
                aria-hidden="true"
                className="shrink-0"
              >
                <path
                  d="M2 4l3 3 3-3"
                  stroke="currentColor"
                  strokeWidth="1.3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="text-tcip-muted"
                />
              </svg>
            </button>
            {subjectMenuOpen && (
              <>
                <div
                  role="presentation"
                  className="fixed inset-0 z-10"
                  onClick={() => setSubjectMenuOpen(false)}
                />
                <div className="absolute left-0 top-full z-20 mt-1 max-h-[75vh] w-72 overflow-auto rounded-md border border-tcip-border bg-tcip-panel py-1 shadow-lg">
                  {subjectNames.map((name) => (
                    <div key={name} className="flex items-center gap-2 px-2 hover:bg-tcip-hover">
                      <span
                        className="h-3.5 w-3.5 shrink-0 rounded-xs border border-tcip-border"
                        style={{ background: subjectColor(name) }}
                        aria-hidden
                      />
                      <button
                        type="button"
                        onClick={() => {
                          setActiveSubject(name);
                          setSubjectMenuOpen(false);
                        }}
                        className="flex flex-1 items-center py-1 text-left text-tcip-fg"
                      >
                        <span className={name === activeSubject ? "font-semibold" : ""}>
                          {name}
                        </span>
                        <span className="ml-auto font-mono text-tcip-muted">
                          {subjectCounts.get(name) ?? 0}
                        </span>
                      </button>
                    </div>
                  ))}
                  <div className="mt-1 border-t border-tcip-border pt-1">
                    <button
                      type="button"
                      onClick={() => {
                        setSubjectMenuOpen(false);
                        void addNewSubject();
                      }}
                      className="w-full px-2 py-1 text-left text-tcip-accent hover:bg-tcip-hover"
                    >
                      New subject
                    </button>
                  </div>
                  <AttributePanel />
                </div>
              </>
            )}
          </div>
        </div>

        {activeSubject && valueAttributes.length > 0 && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            {valueAttributes.map(([name, def]) => (
              <ValueButtons
                key={name}
                attribute={name}
                values={def.values}
                chosen={target ? targetShape?.attributes[name] : activeValues?.[name]}
                digits={name === digitAttribute}
                actsOn={target ? `${name} of the selected shape` : `${name} new boxes take`}
                onChoose={(value) => chooseValue(target, activeSubject, name, value)}
              />
            ))}
          </div>
        )}

        <MenuButton label="Edit" pressed={annotateUi.snap || annotateUi.stream || annotateUi.cut}>
          {(close) => (
            <>
              <MenuItem
                label="Snap"
                pressed={annotateUi.snap}
                onClick={() => setSnap(!annotateUi.snap)}
                disabled={!polygonTools}
                title="Snap to the nearest vertex (s)"
              />
              <MenuItem
                label="Stream"
                pressed={annotateUi.stream}
                onClick={() => setStream(!annotateUi.stream)}
                disabled={!polygonTools}
                title="Freehand vertices (v)"
              />
              <MenuItem
                label="Cut"
                pressed={annotateUi.cut}
                onClick={() => setCut(!annotateUi.cut)}
                disabled={!polygonTools}
                title={
                  polygonTools
                    ? "Click two points on either side of the selected polygon to split it (x)"
                    : "Cut: in polygon mode only"
                }
              />
              <div className="my-1 border-t border-tcip-border" />
              <MenuItem
                label="Undo"
                onClick={() => {
                  undo();
                  close();
                }}
                title="Ctrl+Z"
              />
              <MenuItem
                label="Redo"
                onClick={() => {
                  redo();
                  close();
                }}
                title="Ctrl+Shift+Z"
              />
            </>
          )}
        </MenuButton>

        <MenuButton
          label="View"
          pressed={
            !annotateUi.visible || !view.proposals || (predictionsAvailable && !view.predictions)
          }
        >
          {() => (
            <>
              <MenuItem
                label="Labels"
                pressed={annotateUi.visible}
                onClick={() => setVisible(!annotateUi.visible)}
              />
              <MenuItem
                label="Proposals"
                pressed={view.proposals}
                onClick={() => onView({ ...view, proposals: !view.proposals })}
                title={`The proposals staged on this image (${ANNOTATE_KEYS.hideProposals.label})`}
              />
              <MenuItem
                label="Predictions"
                pressed={view.predictions}
                onClick={() => onView({ ...view, predictions: !view.predictions })}
                disabled={!predictionsAvailable}
                title={
                  predictionsAvailable
                    ? `The selected model's predictions (${ANNOTATE_KEYS.hideProposals.label})`
                    : "Choose predictions on the project card"
                }
              />
            </>
          )}
        </MenuButton>

        <button
          className={dirty ? "tcip-btn-primary h-[30px]" : "tcip-btn h-[30px]"}
          onClick={saving ? onCancelSave : onSave}
          disabled={saveDisabled && !saving}
          title={saving ? "Click to cancel this save" : "Save (Ctrl+S)"}
        >
          {saving ? "Saving" : dirty ? "Save" : "Saved"}
        </button>

        {bandChoice.kind === "banded" && showsBandPicker(bandChoice) && (
          <BandPicker
            info={bandChoice.info}
            selection={bandChoice.selection}
            onChange={bandChoice.choose}
          />
        )}

        <div className="ml-auto flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <div className="flex items-center gap-3">
            <Divider />
            <Stepper
              label="Image"
              noun="image"
              name={imageName}
              position={nav.position}
              total={nav.total}
              canPrev={nav.canPrev}
              canNext={nav.canNext}
              onStep={nav.stepImage}
              onJump={nav.jumpToPosition}
            />
          </div>

          {dataset && (
            <div className="relative">
              <select
                aria-label="Images"
                className="tcip-select h-[30px]"
                value={nav.filter}
                onChange={(e) =>
                  e.target.value === RANK_QUEUE
                    ? setLaunching(true)
                    : setImageFilter(e.target.value as ImageFilter)
                }
                title={`Which images the stepper steps through, by what the labels say of ${dataset.subject ?? "the subject"} or in a review queue's rank order`}
              >
                {IMAGE_FILTERS.filter((f) => f !== "queue" || nav.ranked !== null).map((f) => (
                  <option key={f} value={f}>
                    {`${IMAGE_FILTER_WORDS[f]} (${filteredIndices(dataset.images, annotateUi.imageStates, f, nav.ranked ?? []).length})`}
                  </option>
                ))}
                <option value={RANK_QUEUE} disabled={ranking}>
                  {ranking ? "ranking a review queue" : "rank a review queue"}
                </option>
              </select>
              {launching && (
                <>
                  <div
                    role="presentation"
                    className="fixed inset-0 z-10"
                    onClick={() => setLaunching(false)}
                  />
                  <div className="absolute right-0 top-full z-20 mt-1 rounded-md border border-tcip-border bg-tcip-panel shadow-lg">
                    <ReviewQueueLaunch onLaunched={() => setLaunching(false)} />
                  </div>
                </>
              )}
            </div>
          )}

          <label
            className="flex items-center gap-1.5"
            title={
              !dataset?.subject
                ? "Select a subject first"
                : (labelsReason ?? `Every ${dataset.subject} on this image is annotated (c)`)
            }
          >
            <input
              type="checkbox"
              checked={finished}
              onChange={(e) => onComplete(e.target.checked)}
              disabled={!imageName || subjectState === null || !dataset?.subject}
            />
            {subjectState === "negative" ? "Complete (none)" : "Complete"}
          </label>

          <button
            type="button"
            className="tcip-btn h-[30px]"
            onClick={() => setHelpOpen(true)}
            title="Shortcuts and canvas gestures (?)"
          >
            Help
          </button>
        </div>
      </div>
    </div>
  );
}
