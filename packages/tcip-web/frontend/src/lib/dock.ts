import {
  Actions,
  BorderNode,
  DockLocation,
  type IJsonBorderNode,
  type IJsonModel,
  type IJsonTabNode,
  Model,
  TabNode,
} from "flexlayout-react";

import { DOCKED_PANE_CLASS } from "@/lib/modalKeydown";

/** The work area's tab, which holds the shell or the picker. */
export const WORK = "work";
/** The agent's terminal pane. */
export const TERMINAL = "terminal";
/** The notifications area's pane. */
export const NOTIFICATIONS = "notifications";

/** A supporting pane of the dock, by its tab's id. */
export type PaneId = typeof TERMINAL | typeof NOTIFICATIONS;

/** Where a pane is: shown beside the work area, kept as a tab of the right edge's strip, or
 *  removed from the arrangement. */
export type PaneState = "open" | "minimized" | "closed";

/** Every pane, in the order the right edge's strip and the Panes menu list them. */
export const PANES: readonly PaneId[] = [TERMINAL, NOTIFICATIONS];

/** Each pane's name, on its tab in the strip and in the commands that act on it. */
export const PANE_NAMES: Record<PaneId, string> = {
  [TERMINAL]: "Agent terminal",
  [NOTIFICATIONS]: "Notifications",
};

/** The tab a pane is added to the right border as. The terminal renders once it is first shown and
 *  hosts its own scrolling; the notifications area renders while minimized, so opening it can focus
 *  its heading at once. Neither is dragged, so the arrangement only ever holds the right border's
 *  tabs beside the work area. */
const PANE_TABS: Record<PaneId, IJsonTabNode> = {
  [TERMINAL]: {
    type: "tab",
    id: TERMINAL,
    name: PANE_NAMES[TERMINAL],
    component: TERMINAL,
    contentClassName: DOCKED_PANE_CLASS,
    enableDrag: false,
    enableRenderOnDemand: true,
    enableScrollbars: false,
  },
  [NOTIFICATIONS]: {
    type: "tab",
    id: NOTIFICATIONS,
    name: PANE_NAMES[NOTIFICATIONS],
    component: NOTIFICATIONS,
    contentClassName: DOCKED_PANE_CLASS,
    enableDrag: false,
  },
};

/** The narrowest an open pane gets, and the share of the dock's width it may take, so the work area
 *  keeps the rest: the bounds the agent terminal held itself to in its own column. */
export const PANE_MIN_WIDTH = 320;
const PANE_MAX_SHARE = 0.7;

/** The width a pane opens at in the default arrangement, the notifications area's own. */
const PANE_DEFAULT_WIDTH = 360;

/** The right border as the default arrangement holds it: split, so an open pane takes its width
 *  beside the work area; hidden while it holds no pane; taking no drop. */
const DEFAULT_BORDER: IJsonBorderNode = {
  type: "border",
  location: "right",
  borderType: "split",
  enableAutoHide: true,
  enableDrop: false,
  size: PANE_DEFAULT_WIDTH,
  minSize: PANE_MIN_WIDTH,
  children: [],
};

/** The default arrangement: the work area alone, with no tab strip and nothing dropped into it,
 *  and the right border with both panes closed. */
function defaultLayout(border: IJsonBorderNode = DEFAULT_BORDER): IJsonModel {
  return {
    global: { tabEnableRenderOnDemand: false },
    borders: [border],
    layout: {
      type: "row",
      children: [
        {
          type: "tabset",
          enableTabStrip: false,
          enableDrop: false,
          enableMaximize: false,
          children: [
            {
              type: "tab",
              id: WORK,
              name: "Work",
              component: WORK,
              enableClose: false,
              enableDrag: false,
            },
          ],
        },
      ],
    },
  };
}

export function defaultDockModel(): Model {
  return Model.fromJson(defaultLayout());
}

/** The default arrangement taking the place of `previous`, whose tabs it also holds (the work
 *  area's) stay mounted with their state. */
export function resetDockModel(previous: Model): Model {
  return Model.fromJson(defaultLayout(), previous);
}

function rightBorder(model: Model): BorderNode {
  let border: BorderNode | undefined;
  model.visitNodes((node) => {
    if (node instanceof BorderNode && node.getLocation() === DockLocation.RIGHT) border = node;
  });
  if (border === undefined) throw new Error("the dock's arrangement holds no right border");
  return border;
}

/** Where pane `id` is in `model`. */
export function paneState(model: Model, id: PaneId): PaneState {
  const node = model.getNodeById(id);
  if (!(node instanceof TabNode)) return "closed";
  return node.isSelected() ? "open" : "minimized";
}

/** Show pane `id` beside the work area: select its minimized tab, or add it to the right border
 *  when it is closed. An open pane stays open, since selecting a shown border tab minimizes it. */
export function openPane(model: Model, id: PaneId): void {
  const state = paneState(model, id);
  if (state === "minimized") model.doAction(Actions.selectTab(id));
  else if (state === "closed") {
    model.doAction(
      Actions.addNode(PANE_TABS[id], rightBorder(model).getId(), DockLocation.CENTER, -1, true),
    );
  }
}

/** Keep pane `id` as a tab of the right edge's strip when it is open; otherwise nothing. */
export function minimizePane(model: Model, id: PaneId): void {
  if (paneState(model, id) === "open") model.doAction(Actions.selectTab(id));
}

/** Remove pane `id` from the arrangement; a closed pane stays closed. */
export function closePane(model: Model, id: PaneId): void {
  if (paneState(model, id) !== "closed") model.doAction(Actions.deleteTab(id));
}

/** Minimize pane `id` when it is open, and open it otherwise. */
export function togglePane(model: Model, id: PaneId): void {
  if (paneState(model, id) === "open") minimizePane(model, id);
  else openPane(model, id);
}

/** The bounds an open pane's width keeps in a dock `dockWidth` pixels wide: at least the pane's
 *  narrowest, and at most its share, leaving the work area the rest. */
export function paneWidthBounds(dockWidth: number): { minSize: number; maxSize: number } {
  return {
    minSize: PANE_MIN_WIDTH,
    maxSize: Math.max(PANE_MIN_WIDTH, Math.floor(dockWidth * PANE_MAX_SHARE)),
  };
}

/** Set the right border's bounds from the dock's measured width, bringing a pane outside them back
 *  inside; changes nothing, and tells no listener, when they already hold. */
export function boundPaneWidth(model: Model, dockWidth: number): void {
  const border = rightBorder(model);
  const { minSize, maxSize } = paneWidthBounds(dockWidth);
  const held = border.getSize() as number;
  const size = Math.min(Math.max(held, minSize), maxSize);
  if (border.getMinSize() === minSize && border.getMaxSize() === maxSize && held === size) {
    return;
  }
  model.doAction(Actions.updateNodeAttributes(border.getId(), { minSize, maxSize, size }));
}

/** The browser key the arrangement a person makes is kept under. */
export const ARRANGEMENT_KEY = "tcip.dock_arrangement";

/** Keep `model`'s arrangement in the browser; a browser that keeps nothing leaves the next start
 *  at the default. */
export function keepArrangement(model: Model): void {
  try {
    localStorage.setItem(ARRANGEMENT_KEY, JSON.stringify(model.toJson()));
  } catch {
    /* the arrangement just won't be kept */
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function onlyKeys(value: Record<string, unknown>, keys: readonly string[]): boolean {
  return Object.keys(value).every((key) => keys.includes(key));
}

/** The panes a kept border holds, in its order, when it is the right border, split and shown, with
 *  each tab a known pane at most once; null otherwise. */
function keptPanes(border: Record<string, unknown>): PaneId[] | null {
  if (border.type !== "border" || border.location !== "right") return null;
  if ((border.borderType ?? "split") !== "split" || border.show === false) return null;
  if (!Array.isArray(border.children)) return null;
  const panes: PaneId[] = [];
  for (const tab of border.children) {
    if (!isRecord(tab) || tab.type !== "tab") return null;
    const pane = PANES.find((id) => id === tab.id && id === tab.component);
    if (pane === undefined || panes.includes(pane)) return null;
    panes.push(pane);
  }
  return panes;
}

/** Whether a kept layout is the work area's tab alone, in one tabset under the root row. */
function keptWorkAlone(layout: unknown): boolean {
  if (!isRecord(layout) || layout.type !== "row" || !Array.isArray(layout.children)) return false;
  const [tabset, ...others] = layout.children as unknown[];
  if (others.length || !isRecord(tabset) || tabset.type !== "tabset") return false;
  if (!Array.isArray(tabset.children) || tabset.children.length !== 1) return false;
  const [work] = tabset.children as unknown[];
  return isRecord(work) && work.type === "tab" && work.id === WORK && work.component === WORK;
}

/**
 * The arrangement kept in the browser, at a start in a window `windowWidth` pixels wide: accepted
 * only when it is exactly the work area's tab alone, one right border, split and shown, holding at
 * most one tab of each known pane, no sublayout, and a pane width inside the bounds that window
 * gives; anything else, a kept value that does not parse included, starts from the default. The
 * terminal comes back minimized, so a start never opens it by itself.
 */
export function startingDockModel(windowWidth: number): Model {
  let kept: unknown;
  try {
    kept = JSON.parse(localStorage.getItem(ARRANGEMENT_KEY) ?? "null");
  } catch {
    return defaultDockModel();
  }
  if (!isRecord(kept) || !onlyKeys(kept, ["global", "borders", "layout", "subLayouts"])) {
    return defaultDockModel();
  }
  const { borders, layout, subLayouts } = kept;
  if (subLayouts !== undefined && !(isRecord(subLayouts) && Object.keys(subLayouts).length === 0)) {
    return defaultDockModel();
  }
  if (!keptWorkAlone(layout) || !Array.isArray(borders) || borders.length !== 1) {
    return defaultDockModel();
  }
  const [border] = borders as unknown[];
  const panes = isRecord(border) ? keptPanes(border) : null;
  if (!isRecord(border) || panes === null) return defaultDockModel();
  const { size, selected } = border;
  const { minSize, maxSize } = paneWidthBounds(windowWidth);
  if (typeof size !== "number" || !Number.isFinite(size) || size < minSize || size > maxSize) {
    return defaultDockModel();
  }
  const shown = typeof selected === "number" ? panes[selected] : undefined;
  return Model.fromJson(
    defaultLayout({
      ...DEFAULT_BORDER,
      size,
      selected: shown === undefined || shown === TERMINAL ? -1 : panes.indexOf(shown),
      children: panes.map((id) => PANE_TABS[id]),
    }),
  );
}
