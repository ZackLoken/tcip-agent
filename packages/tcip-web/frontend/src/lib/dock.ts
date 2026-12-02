import {
  Actions,
  DockLocation,
  type IJsonModel,
  type IJsonRowNode,
  type IJsonTabNode,
  type IJsonTabSetNode,
  Model,
  type Node,
  RowNode,
  TabNode,
  TabSetNode,
} from "flexlayout-react";

import { DOCKED_PANE_CLASS } from "@/lib/modalKeydown";

/** The work area's tab, which holds the shell or the picker. */
export const WORK = "work";
/** The tab set holding the work area's tab alone. */
export const WORK_SET = "work-set";
/** The Annotate photo's layers: its subjects, its flags and the review source drawn. */
export const LAYERS = "layers";
/** The agent's terminal pane. */
export const TERMINAL = "terminal";
/** The notifications area's pane. */
export const NOTIFICATIONS = "notifications";
/** The shortcuts and canvas gestures. */
export const HELP = "help";

/** A supporting pane of the dock, by its tab's id. */
export type PaneId = typeof LAYERS | typeof TERMINAL | typeof NOTIFICATIONS | typeof HELP;

/** Whether a pane is a row of the right column or removed from the arrangement. */
export type PaneState = "open" | "closed";

/** Every pane, in the order the right column stacks them from the top and the top bar's buttons
 *  read. */
export const PANES: readonly PaneId[] = [LAYERS, TERMINAL, NOTIFICATIONS, HELP];

/** Each pane's name, on its row's header and in the commands that act on it. */
export const PANE_NAMES: Record<PaneId, string> = {
  [LAYERS]: "Layers",
  [TERMINAL]: "Agent terminal",
  [NOTIFICATIONS]: "Notifications",
  [HELP]: "Help",
};

/** The tab a pane is added to the right column as. Layers and help take the canvas's keys, so the
 *  digits and the review keys still answer after a click on one of their rows; the terminal and the
 *  notifications area keep keys typed in them. The terminal renders once it is first shown and
 *  hosts its own scrolling; no tab is dragged or closed from a strip. */
function paneTab(id: PaneId): IJsonTabNode {
  return {
    type: "tab",
    id,
    name: PANE_NAMES[id],
    component: id,
    ...(id === TERMINAL || id === NOTIFICATIONS ? { contentClassName: DOCKED_PANE_CLASS } : {}),
    ...(id === TERMINAL ? { enableRenderOnDemand: true, enableScrollbars: false } : {}),
  };
}

/** The narrowest an open pane's column gets, and the share of the dock's width the column may
 *  take, so the work area keeps the rest: the bounds the agent terminal held itself to. */
export const PANE_MIN_WIDTH = 320;
const PANE_MAX_SHARE = 0.7;

/** The lowest a pane's row gets in the column; set by eye so a row keeps its header and two lines
 *  of its content, provisional. */
export const PANE_MIN_HEIGHT = 96;

/** The width the column opens at, the notifications area's own. */
const PANE_DEFAULT_WIDTH = 360;

/** The tab set a pane's row is, holding that pane's tab alone. */
function paneSet(id: PaneId, weight?: number): IJsonTabSetNode {
  return {
    type: "tabset",
    id: `${id}-set`,
    children: [paneTab(id)],
    ...(weight && { weight }),
  };
}

/** The arrangement the dock starts from: the work area, and beside it the column of `column`'s
 *  panes, each `[pane, weight]`, top to bottom, the column `columnWeight` to the work area's
 *  `workWeight`. No tab set draws a tab strip, since each pane draws its own header, and none
 *  takes a drop or maximizes. */
function layoutOf(
  column: [PaneId, number | undefined][] = [],
  [workWeight, columnWeight]: [number, number] = [100, 0],
): IJsonModel {
  const work: IJsonTabSetNode = {
    type: "tabset",
    id: WORK_SET,
    enableDeleteWhenEmpty: false,
    weight: workWeight,
    children: [
      {
        type: "tab",
        id: WORK,
        name: "Work",
        component: WORK,
      },
    ],
  };
  const panes = column.map(([id, weight]) => paneSet(id, weight));
  const side: (IJsonTabSetNode | IJsonRowNode)[] =
    panes.length === 0
      ? []
      : panes.length === 1
        ? [{ ...panes[0], weight: columnWeight }]
        : [{ type: "row", weight: columnWeight, children: panes }];
  return {
    global: {
      tabEnableRenderOnDemand: false,
      tabEnableClose: false,
      tabEnableDrag: false,
      tabSetEnableTabStrip: false,
      tabSetEnableDrop: false,
      tabSetEnableMaximize: false,
      tabSetMinWidth: PANE_MIN_WIDTH,
      tabSetMinHeight: PANE_MIN_HEIGHT,
    },
    borders: [],
    layout: { type: "row", children: [work, ...side] },
  };
}

export function defaultDockModel(): Model {
  return Model.fromJson(layoutOf());
}

/** The tab set of pane `id`'s row, or none while it is closed. */
function rowOf(model: Model, id: PaneId): TabSetNode | null {
  const parent = model.getNodeById(id)?.getParent();
  return parent instanceof TabSetNode ? parent : null;
}

/** Where pane `id` is in `model`. */
export function paneState(model: Model, id: PaneId): PaneState {
  return model.getNodeById(id) instanceof TabNode ? "open" : "closed";
}

/** The open panes of `model`, top to bottom. */
export function openPanes(model: Model): PaneId[] {
  return PANES.filter((id) => paneState(model, id) === "open");
}

/** The share of the column's height each pane's row held when it was last closed, by model. */
const closedShares = new WeakMap<Model, Map<PaneId, number>>();

const weightOf = (node: Node): number =>
  node instanceof TabSetNode || node instanceof RowNode ? node.getWeight() : 0;

/** The column pane `id`'s row stands in beside other rows, or none while it is closed or the
 *  column's one row. */
function columnOf(model: Model, id: PaneId): RowNode | null {
  const column = rowOf(model, id)?.getParent();
  return column instanceof RowNode && column !== model.getRootRow() ? column : null;
}

/** Show pane `id` as a row of the right column, in the column's order: above the next open pane,
 *  below the one before it, or, while the column holds none, as the column beside the work area
 *  at its default width. A pane closed from beside other rows takes back the share of the
 *  column's height it held, the other rows keeping their proportions. An open pane stays open. */
export function openPane(model: Model, id: PaneId): void {
  if (paneState(model, id) === "open") return;
  const at = PANES.indexOf(id);
  const open = openPanes(model);
  const below = open.find((other) => PANES.indexOf(other) > at);
  const above = open.findLast((other) => PANES.indexOf(other) < at);
  const add = (to: string, where: DockLocation) => {
    model.doAction(Actions.addNode(paneTab(id), to, where, -1, true));
  };
  const share = closedShares.get(model)?.get(id);
  closedShares.get(model)?.delete(id);
  if (below || above) {
    // The open rows' heights before the add, which splits a neighbor's; one row alone is the column.
    const heights = new Map(
      open.map((other) => [other, open.length > 1 ? rowOf(model, other)!.getWeight() : 1]),
    );
    if (below) add(rowOf(model, below)!.getId(), DockLocation.TOP);
    else add(rowOf(model, above!)!.getId(), DockLocation.BOTTOM);
    const column = columnOf(model, id);
    if (share === undefined || !column) return;
    const others = [...heights.values()].reduce((sum, height) => sum + height, 0);
    const weights = openPanes(model).map((pane) =>
      pane === id ? share : (heights.get(pane)! / others) * (1 - share),
    );
    model.doAction(
      Actions.adjustWeights(
        column.getId(),
        weights.map((weight) => weight * 100),
      ),
    );
  } else {
    add(WORK_SET, DockLocation.RIGHT);
    const root = model.getRootRow();
    if (!root) return;
    const width = root.getRect().width;
    if (width > PANE_DEFAULT_WIDTH) {
      model.doAction(
        Actions.adjustWeights(root.getId(), [width - PANE_DEFAULT_WIDTH, PANE_DEFAULT_WIDTH]),
      );
    }
  }
}

/** Remove pane `id` from the arrangement, its row's height going to the rows beside it and its
 *  share of the column kept for its next opening; a closed pane stays closed. */
export function closePane(model: Model, id: PaneId): void {
  if (paneState(model, id) !== "open") return;
  const set = rowOf(model, id);
  const column = columnOf(model, id);
  if (set && column) {
    const total = column.getChildren().reduce((sum, row) => sum + weightOf(row), 0);
    const shares = closedShares.get(model) ?? new Map<PaneId, number>();
    closedShares.set(model, shares.set(id, set.getWeight() / total));
  }
  model.doAction(Actions.deleteTab(id));
}

/** Close pane `id` when it is open, and open it otherwise. */
export function togglePane(model: Model, id: PaneId): void {
  if (paneState(model, id) === "open") closePane(model, id);
  else openPane(model, id);
}

/** The narrowest the work area gets in a dock `dockWidth` pixels wide: what the column's largest
 *  share leaves it. */
export function workMinWidth(dockWidth: number): number {
  return Math.floor(dockWidth * (1 - PANE_MAX_SHARE));
}

/** Hold the work area at least `workMinWidth` of the dock's measured width, so the column never
 *  takes more than its share; changes nothing, and tells no listener, when it already holds. */
export function boundPaneWidth(model: Model, dockWidth: number): void {
  const minWidth = workMinWidth(dockWidth);
  const work = model.getNodeById(WORK_SET);
  if (!(work instanceof TabSetNode) || work.getAttrMinWidth() === minWidth) return;
  model.doAction(Actions.updateNodeAttributes(WORK_SET, { minWidth }));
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

const isWeight = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value) && value > 0;

/** The pane a kept row holds and its weight, when it is a tab set holding one known pane's tab
 *  alone; null otherwise. */
function keptRow(node: unknown): [PaneId, number | undefined] | null {
  if (!isRecord(node) || node.type !== "tabset" || !Array.isArray(node.children)) return null;
  if (node.weight !== undefined && !isWeight(node.weight)) return null;
  const [tab, ...others] = node.children as unknown[];
  if (others.length || !isRecord(tab) || tab.type !== "tab") return null;
  const pane = PANES.find((id) => id === tab.id && id === tab.component);
  return pane === undefined ? null : [pane, node.weight];
}

/** The column a kept layout holds, its panes in order with their weights and the work area's and
 *  the column's weights, when the layout is the work area's tab alone in its tab set, beside at
 *  most one column of known panes, each once, in the column's order; null otherwise. */
function keptColumn(
  layout: unknown,
): { panes: [PaneId, number | undefined][]; weights: [number, number] } | null {
  if (!isRecord(layout) || layout.type !== "row" || !Array.isArray(layout.children)) return null;
  const [work, side, ...others] = layout.children as unknown[];
  if (others.length || !isRecord(work) || work.type !== "tabset") return null;
  if (!Array.isArray(work.children) || work.children.length !== 1) return null;
  const [tab] = work.children as unknown[];
  if (!isRecord(tab) || tab.id !== WORK || tab.component !== WORK) return null;
  if (side === undefined) return { panes: [], weights: [100, 0] };
  if (!isRecord(side) || !isWeight(work.weight) || !isWeight(side.weight)) return null;
  const rows =
    side.type === "row" && Array.isArray(side.children)
      ? (side.children as unknown[]).map(keptRow)
      : [keptRow(side)];
  const panes = rows.filter((row) => row !== null);
  const ids = panes.map(([id]) => id);
  const ordered = ids.every((id, i) => i === 0 || PANES.indexOf(ids[i - 1]) < PANES.indexOf(id));
  if (panes.length === 0 || panes.length !== rows.length || !ordered) return null;
  return { panes, weights: [work.weight, side.weight] };
}

/**
 * The arrangement kept in the browser: accepted only when it is exactly the work area's tab alone
 * beside at most one column of known panes, each once, in the column's order, with no border and
 * no sublayout; anything else, a kept value that does not parse included, starts from the
 * default. The terminal comes back closed, so a start never opens it by itself.
 */
export function startingDockModel(): Model {
  let kept: unknown;
  try {
    kept = JSON.parse(localStorage.getItem(ARRANGEMENT_KEY) ?? "null");
  } catch {
    return defaultDockModel();
  }
  if (
    !isRecord(kept) ||
    Object.keys(kept).some((key) => !["global", "borders", "layout", "subLayouts"].includes(key))
  ) {
    return defaultDockModel();
  }
  const { borders, layout, subLayouts } = kept;
  if (subLayouts !== undefined && !(isRecord(subLayouts) && Object.keys(subLayouts).length === 0)) {
    return defaultDockModel();
  }
  if (borders !== undefined && !(Array.isArray(borders) && borders.length === 0)) {
    return defaultDockModel();
  }
  const column = keptColumn(layout);
  if (column === null) return defaultDockModel();
  const panes = column.panes.filter(([id]) => id !== TERMINAL);
  return Model.fromJson(layoutOf(panes, panes.length ? column.weights : [100, 0]));
}

/** The id of pane `id`'s heading, which takes the keyboard when the pane is opened. */
export const paneHeadingId = (id: PaneId): string => `${id}-heading`;

/** Take the keyboard to pane `id`'s heading once the pane is drawn. */
export function focusPane(id: PaneId): void {
  requestAnimationFrame(() => document.getElementById(paneHeadingId(id))?.focus());
}

/** The id of the top bar's button opening and closing pane `id`. */
export const paneButtonId = (id: PaneId): string => `${id}-pane-button`;
