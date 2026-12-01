import type { StateCreator } from "zustand";

import {
  type CaptureImage,
  GUI_STATE_DEFAULTS,
  type RefusedChoice,
  type SnapshotProject,
  type StateSnapshotMessage,
} from "@/api/types.generated";
import {
  datasetKey,
  loadDatasetUi,
  loadLastTab,
  recordLastTab,
  saveDatasetUi,
} from "@/lib/datasetUiState";
import type { ReviewItem } from "@/lib/reviewItems";
import type { HostSize } from "@/lib/viewGeometry";
import type { AppState } from "@/store/appState";
import {
  type AnnotationRef,
  type ColorBy,
  type DatasetSelection,
  type GuiState,
  type Mode,
  type TabName,
  TOOL_ARRAY,
  type ViewState,
} from "@/store/types";

/** Each subject's active value of each attribute it declares, by subject then attribute. */
export type ActiveValues = Record<string, Record<string, string>>;

/** The annotation a value chosen for `subject` lands on: the focused item when it is an
 *  annotation of `subject`, else none. */
export function valueTarget(focused: ReviewItem | null, subject: string): AnnotationRef | null {
  return focused?.kind === "annotation" && focused.annotation.subject === subject
    ? { shape: focused.shape, index: focused.ref }
    : null;
}

/** An annotation's `attributes` once `value` of `attribute` is chosen for it (null unsets it), or
 *  null when they already hold that, so choosing the value held changes nothing. */
export function valueChosen(
  attributes: Record<string, string>,
  attribute: string,
  value: string | null,
): Record<string, string> | null {
  return (attributes[attribute] ?? null) === value ? null : withValue(attributes, attribute, value);
}

/** `values` with `attribute` set to `value`, or without it when `value` is null. */
function withValue(
  values: Record<string, string>,
  attribute: string,
  value: string | null,
): Record<string, string> {
  const next = { ...values };
  if (value === null) delete next[attribute];
  else next[attribute] = value;
  return next;
}

/** True when two selections name a different (dataset_root, date, subject): a different dataset
 *  whose own position the browser adopts. */
export function datasetIdentityChanged(a: DatasetSelection, b: DatasetSelection): boolean {
  return a.dataset_root !== b.dataset_root || a.date !== b.date || a.subject !== b.subject;
}

/** ``gui`` holding ``dataset`` and ``refused_choice``, the pair the backend owns, set together. */
function holding(
  gui: GuiState,
  dataset: DatasetSelection | null,
  refused_choice: RefusedChoice | null,
): GuiState {
  return { ...gui, dataset, refused_choice };
}

/** The tab a project opens on: the one last worked in, else the default tab. */
function landingTab(project: SnapshotProject | null): TabName {
  return (project && loadLastTab(project.id)) ?? GUI_STATE_DEFAULTS.active_tab;
}

/** The incoming snapshot's GUI state, on ``project``'s landing tab. */
function adoptedGui(incoming: GuiState, project: SnapshotProject | null): GuiState {
  return { ...incoming, active_tab: landingTab(project) };
}

/** The open project's directory, or null when the backend has none open. */
export const selectProjectRoot = (s: Pick<AppState, "openProject">): string | null =>
  s.openProject?.path ?? null;

/** The selected capture's dataset root, or null when no capture is selected. */
export const selectDatasetRoot = ({ gui: { dataset } }: Pick<AppState, "gui">): string | null =>
  dataset && dataset.dataset_root;

export interface GuiSlice {
  /** Server-synchronized state (mirrors backend GuiState). */
  gui: GuiState;
  /** The project the backend has open, from its state envelope or the open request's answer. */
  openProject: SnapshotProject | null;
  /** Highest backend state version applied; used to drop stale snapshot replays. */
  wsVersion: number;
  /** This backend process's launch identity, from the envelope; a change accepts a lower
   *  wsVersion instead of dropping it as a stale replay (a restarted backend's own snapshot). */
  wsEpoch: string | null;
  /** The image the Annotate canvas last showed, kept past the tab's unmount. */
  canvasShownImage: CaptureImage | null;
  /** The attribute values a newly drawn box of each subject takes; held by this page only, sent
   *  nowhere and empty again after a reload. */
  activeValues: ActiveValues;
  /** What the canvas's outline colors say; held by this page only, the attribute after a reload. */
  colorBy: ColorBy;
  /** Whether the help overlay is open. */
  helpOpen: boolean;
  /** Whether the Annotate canvas's Subjects pane shows its body; held by this page only. */
  subjectsPaneOpen: boolean;
  /** The Annotate canvas stage's own measurement of its host; null while none is mounted or it
   *  has at most one pixel on a side. */
  canvasHost: HostSize | null;

  patchGui: (partial: Partial<GuiState>) => void;
  /** Clear the dataset selection, returning the GUI to the project front door. */
  clearDataset: () => void;
  /** Persist the current dataset's position before switching away. Call synchronously before the
   *  async /dataset/select so a broadcast can't move it mid-await. */
  saveCurrentDatasetUi: () => void;
  /** Adopt a new dataset selection of ``project`` in one store update, restoring the selection's
   *  saved position when the user has been here before (else the selection's own values).
   *  Establishes the new identity locally so a same-identity backend snapshot keeps the restored
   *  index instead of resetting it to 0. A selection empties the refused choice; a null one, for
   *  which no select answered, keeps the refused choice the page holds for the open ``project``
   *  and holds none for another. */
  applyRestoredDataset: (sel: DatasetSelection | null, project: SnapshotProject) => void;
  /**
   * Apply a backend state snapshot by ownership: the backend owns the dataset selection, the
   * refused choice and the open project; the browser owns navigation/view/mode/subject state and
   * keeps its own copy. The envelope's project and epoch are adopted in this one update.
   */
  mergeSnapshot: (envelope: StateSnapshotMessage) => void;
  setActiveTab: (tab: TabName) => void;
  setView: (view: ViewState) => void;
  setMode: (mode: Mode) => void;
  setActiveSubject: (subject: string | null) => void;
  setCanvasShownImage: (image: CaptureImage | null) => void;
  /** Choose `value` of `subject`'s `attribute`, or unset it with null, as the active value and,
   *  with `target`, an annotation of `subject`, as that annotation's value in one undoable edit.
   *  Choosing the value already held leaves it held. */
  chooseValue: (
    target: AnnotationRef | null,
    subject: string,
    attribute: string,
    value: string | null,
  ) => void;
  setColorBy: (colorBy: ColorBy) => void;
  setHelpOpen: (open: boolean) => void;
  setSubjectsPaneOpen: (open: boolean) => void;
  setCanvasHost: (host: HostSize | null) => void;
}

export const createGuiSlice: StateCreator<AppState, [], [], GuiSlice> = (set, get) => ({
  gui: GUI_STATE_DEFAULTS,
  openProject: null,
  wsVersion: 0,
  wsEpoch: null,
  canvasShownImage: null,
  activeValues: {},
  colorBy: "attribute",
  helpOpen: false,
  subjectsPaneOpen: true,
  canvasHost: null,

  patchGui: (partial) => set((s) => ({ gui: { ...s.gui, ...partial } })),
  clearDataset: () => set((s) => ({ gui: holding(s.gui, null, null) })),

  saveCurrentDatasetUi: () => {
    const s = get();
    if (!s.openProject || !s.gui.dataset) return;
    saveDatasetUi(datasetKey(s.openProject, s.gui.dataset), {
      index: s.gui.dataset.current_image_index,
    });
  },

  applyRestoredDataset: (sel, project) => {
    if (project.id !== get().openProject?.id) get().leaveProjectSession(project.id);
    set((s) => {
      const restored = sel && loadDatasetUi(datasetKey(project, sel));
      return {
        gui: holding(
          { ...s.gui, active_tab: landingTab(project) },
          sel && restored && sel.images.length
            ? {
                ...sel,
                current_image_index: Math.max(0, Math.min(restored.index, sel.images.length - 1)),
              }
            : sel,
          sel === null && project.id === s.openProject?.id ? s.gui.refused_choice : null,
        ),
        openProject: project,
      };
    });
  },

  mergeSnapshot: ({ state: incoming, version, project, epoch }) => {
    let adoptedOther = false;
    set((s) => {
      // A moved epoch is a restarted backend's own replay: accepted regardless of version, since
      // its lower-numbered first snapshot would otherwise drop as a stale one.
      const epochChanged = epoch !== s.wsEpoch;
      if (!epochChanged && version < s.wsVersion) return s;
      const nextVersion = epochChanged ? version : Math.max(s.wsVersion, version);
      const local = s.gui;
      const inDs = incoming.dataset;

      // The backend names which project is open; a different one (or none) leaves nothing of
      // the previous project's dataset in the browser.
      if (project?.id !== s.openProject?.id) {
        adoptedOther = true;
        return {
          gui: project ? adoptedGui(incoming, project) : holding(local, null, null),
          openProject: project,
          wsVersion: nextVersion,
          wsEpoch: epoch,
        };
      }

      if (!inDs) {
        return {
          gui: holding(local, null, incoming.refused_choice),
          wsVersion: nextVersion,
          wsEpoch: epoch,
        };
      }

      // Boot hydration: no local dataset to protect, so adopt the persisted mode/filters/position;
      // the tab is the client's per-project record (backend active_tab only moves on agent focus).
      if (!local.dataset) {
        return {
          gui: adoptedGui(incoming, project),
          wsVersion: nextVersion,
          wsEpoch: epoch,
        };
      }

      if (datasetIdentityChanged(inDs, local.dataset)) {
        // New dataset selection: adopt it wholesale (including its index). The active tab stays
        // put.
        return {
          gui: holding(local, inDs, incoming.refused_choice),
          wsVersion: nextVersion,
          wsEpoch: epoch,
        };
      }
      // Same capture: the backend's selection and images, at the user's own position in them.
      return {
        gui: holding(
          local,
          {
            ...inDs,
            current_image_index: Math.min(
              local.dataset.current_image_index,
              Math.max(0, inDs.images.length - 1),
            ),
          },
          incoming.refused_choice,
        ),
        wsVersion: nextVersion,
        wsEpoch: epoch,
      };
    });
    if (adoptedOther) {
      get().leaveProjectSession(project?.id ?? null);
      get().supersedeOpen(project?.id ?? null);
    }
  },

  setActiveTab: (active_tab) =>
    set((s) => {
      // Write-through so the next open of this project resumes on the tab last worked in.
      if (s.openProject) recordLastTab(s.openProject.id, active_tab);
      return { gui: { ...s.gui, active_tab } };
    }),
  setView: (view) => set((s) => ({ gui: { ...s.gui, view } })),
  // Focus belongs to the selected tool: switching tools drops it.
  setMode: (mode) =>
    set((s) =>
      mode === s.gui.mode ? s : { gui: { ...s.gui, mode }, canvas: { ...s.canvas, focus: null } },
    ),
  setActiveSubject: (active_subject) => set((s) => ({ gui: { ...s.gui, active_subject } })),
  setCanvasShownImage: (canvasShownImage) => set({ canvasShownImage }),
  chooseValue: (target, subject, attribute, value) => {
    const { canvas, update } = get();
    const array = target && TOOL_ARRAY[target.shape];
    const shape = array && target ? canvas[array][target.index] : undefined;
    const attributes = shape && valueChosen(shape.attributes, attribute, value);
    if (array && target && shape?.subject === subject && attributes) {
      update(array, target.index, { ...shape, attributes });
    }
    set((s) => ({
      activeValues: {
        ...s.activeValues,
        [subject]: withValue(s.activeValues[subject] ?? {}, attribute, value),
      },
    }));
  },
  setColorBy: (colorBy) => set({ colorBy }),
  setHelpOpen: (helpOpen) => set({ helpOpen }),
  setSubjectsPaneOpen: (subjectsPaneOpen) => set({ subjectsPaneOpen }),
  setCanvasHost: (canvasHost) => set({ canvasHost }),
});
