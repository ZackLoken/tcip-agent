/**
 * Annotate-tab toolbar: the tool mode (Point, Box, Polygon) with the engine prompt; the Edit menu
 * (Snap, Stream, Cut, Undo, Redo), the View menu (Labels, Proposals, Predictions), Save and the
 * band picker for a multispectral image; then the image stepper with its filter by annotation
 * status or a review queue's rank order, whose select also opens the review queue's launch, the
 * Complete control and Help.
 */

import { useState, type ReactNode } from "react";

import { EnginePrompt } from "@/components/annotate/EnginePrompt";
import { ReviewQueueLaunch } from "@/components/annotate/ReviewQueueLaunch";
import { BandPicker } from "@/components/BandPicker";
import { MenuButton, MenuItem } from "@/components/MenuButton";
import { Stepper } from "@/components/Stepper";
import { unended } from "@/hooks/jobPoll";
import { useImageNav } from "@/hooks/useImageNav";
import { useReviewQueuePoll } from "@/hooks/useReviewQueue";
import { FIT_MORE, useRowFit } from "@/hooks/useRowFit";
import { ANNOTATE_KEYS } from "@/lib/annotateKeys";
import { showsBandPicker, type BandChoice } from "@/lib/bandSelection";
import {
  filteredIndices,
  IMAGE_FILTER_WORDS,
  IMAGE_FILTERS,
  type ImageFilter,
} from "@/lib/imageFilter";
import { currentImage } from "@/lib/paths";
import { useStore } from "@/store";
import { labelsRefusal } from "@/store/slices/canvas";
import { isFinished, type AnnotateView, type SubjectState } from "@/store/types";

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
}) {
  const dataset = useStore((s) => s.gui.dataset);
  const mode = useStore((s) => s.gui.mode);
  const setMode = useStore((s) => s.setMode);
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

  const imageName = currentImage(dataset)?.name ?? null;
  const nav = useImageNav();
  const ranking = annotateUi.reviewQueue !== null && unended(annotateUi.reviewQueue.state);
  const [launching, setLaunching] = useState(false);
  useReviewQueuePoll();
  const finished = isFinished(subjectState);
  const polygonTools = mode === "polygon";

  const setHelpOpen = useStore((s) => s.setHelpOpen);

  const bands = bandChoice.kind === "banded" && showsBandPicker(bandChoice) ? bandChoice : null;
  const fit = useRowFit([
    { key: "help", fold: false },
    { key: "tools", fold: false },
    { key: "name", fold: false },
    {
      key: "prompt",
      fold: true,
      form: `${annotateUi.prompt ? "armed" : "idle"} ${proposing ? "proposing" : ""}`,
    },
    ...(bands ? [{ key: "bands", fold: true }] : []),
    ...(dataset ? [{ key: "images", fold: true }] : []),
    { key: "edit", fold: true },
    { key: "view", fold: true },
  ]);
  const editPressed = annotateUi.snap || annotateUi.stream || annotateUi.cut;
  const viewPressed =
    !annotateUi.visible || !view.proposals || (predictionsAvailable && !view.predictions);

  const editItems = (close: () => void) => (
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
  );

  const viewItems = (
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
  );

  const prompt = <EnginePrompt proposing={proposing} onPhrase={onPhrase} onPropose={onPropose} />;

  const bandPicker = bands && (
    <BandPicker info={bands.info} selection={bands.selection} onChange={bands.choose} />
  );

  const images = dataset && (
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
  );

  const folds = [
    { key: "prompt", shown: true, active: annotateUi.prompt, render: () => prompt },
    {
      key: "edit",
      shown: true,
      active: editPressed,
      render: (close: () => void) => <MenuSection label="Edit">{editItems(close)}</MenuSection>,
    },
    {
      key: "view",
      shown: true,
      active: viewPressed,
      render: () => <MenuSection label="View">{viewItems}</MenuSection>,
    },
    { key: "bands", shown: !!bandPicker, active: false, render: () => bandPicker },
    {
      key: "images",
      shown: !!images,
      active: nav.filter !== "all" || launching,
      render: () => images,
    },
  ].filter((f) => f.shown && fit.folded(f.key));

  return (
    <div className="shrink-0 border-b border-tcip-border bg-tcip-panel">
      <div
        ref={fit.rowRef}
        className={`min-h-topbar flex items-center gap-x-3 px-3 py-1 ${fit.wraps ? "flex-wrap gap-y-1.5" : ""}`}
      >
        <div
          data-fit="tools"
          className="inline-flex shrink-0 gap-0.5 rounded border border-tcip-border bg-tcip-bg p-0.5"
          role="group"
          aria-label="Tool"
        >
          {(["point", "box", "polygon"] as const).map((tool) => {
            const name = tool.charAt(0).toUpperCase() + tool.slice(1);
            return (
              <button
                key={tool}
                aria-pressed={mode === tool}
                aria-label={fit.shrunk("tools") ? name : undefined}
                onClick={() => setMode(tool)}
                title={MODE_TITLES[tool]}
                className={`flex h-7 items-center gap-1.5 rounded-[4px] font-semibold transition-colors ${
                  fit.shrunk("tools") ? "px-2" : "px-2.5"
                } ${mode === tool ? "bg-tcip-accent text-white" : "text-tcip-muted hover:text-tcip-fg"}`}
              >
                {MODE_ICONS[tool]}
                {!fit.shrunk("tools") && name}
              </button>
            );
          })}
        </div>

        {!fit.folded("prompt") && (
          <div data-fit="prompt" className="shrink-0">
            {prompt}
          </div>
        )}

        <div data-fit="divider-tools" className="shrink-0">
          <Divider />
        </div>

        {!fit.folded("edit") && (
          <div data-fit="edit" className="shrink-0">
            <MenuButton label="Edit" pressed={editPressed}>
              {editItems}
            </MenuButton>
          </div>
        )}

        {!fit.folded("view") && (
          <div data-fit="view" className="shrink-0">
            <MenuButton label="View" pressed={viewPressed}>
              {() => viewItems}
            </MenuButton>
          </div>
        )}

        <button
          data-fit="save"
          className={`shrink-0 ${dirty ? "tcip-btn-primary h-[30px]" : "tcip-btn h-[30px]"}`}
          onClick={saving ? onCancelSave : onSave}
          disabled={saveDisabled && !saving}
          title={saving ? "Click to cancel this save" : "Save (Ctrl+S)"}
        >
          {saving ? "Saving" : dirty ? "Save" : "Saved"}
        </button>

        {bandPicker && !fit.folded("bands") && (
          <div data-fit="bands" className="shrink-0">
            {bandPicker}
          </div>
        )}

        <div data-fit="divider-image" className="ml-auto shrink-0">
          <Divider />
        </div>

        <div data-fit="name" className="shrink-0">
          <Stepper
            label="Image"
            noun="image"
            name={imageName}
            narrow={fit.shrunk("name")}
            position={nav.position}
            total={nav.total}
            canPrev={nav.canPrev}
            canNext={nav.canNext}
            onStep={nav.stepImage}
            onJump={nav.jumpToPosition}
          />
        </div>

        {images && !fit.folded("images") && (
          <div data-fit="images" className="shrink-0">
            {images}
          </div>
        )}

        <label
          data-fit="complete"
          className="flex shrink-0 items-center gap-1.5 whitespace-nowrap"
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
          data-fit="help"
          type="button"
          className={`tcip-btn h-[30px] shrink-0 ${fit.shrunk("help") ? "w-[30px] px-0" : ""}`}
          onClick={() => setHelpOpen(true)}
          aria-label={fit.shrunk("help") ? "Help" : undefined}
          title="Shortcuts and canvas gestures (?)"
        >
          {fit.shrunk("help") ? "?" : "Help"}
        </button>

        {/* Mounted while hidden, so an open More stays open while the row measures a folded
            control's new form on the line. */}
        <div
          data-fit={folds.length > 0 ? FIT_MORE : undefined}
          hidden={folds.length === 0}
          className="shrink-0"
        >
          <MenuButton
            label="More"
            title="The toolbar's controls that do not fit on its line"
            pressed={folds.some((f) => f.active)}
            alignEnd
          >
            {(close) => (
              <div className="flex w-max max-w-[min(26rem,90vw)] flex-col gap-2 px-2 py-1">
                {folds.map((f) => (
                  <div key={f.key}>{f.render(close)}</div>
                ))}
              </div>
            )}
          </MenuButton>
        </div>
      </div>
    </div>
  );
}

/** A folded menu's rows inside the More menu, under the menu's own name. */
function MenuSection({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div role="group" aria-label={label} className="-mx-2">
      <div className="px-3 pb-0.5 text-[12px] text-tcip-muted">{label}</div>
      {children}
    </div>
  );
}
