import { Actions, type Model, RowNode, TabSetNode } from "flexlayout-react";
import { beforeEach, describe, expect, it } from "vitest";

import {
  ARRANGEMENT_KEY,
  boundPaneWidth,
  closePane,
  defaultDockModel,
  HELP,
  keepArrangement,
  LAYERS,
  NOTIFICATIONS,
  openPane,
  openPanes,
  type PaneId,
  PANES,
  paneState,
  startingDockModel,
  TERMINAL,
  togglePane,
  WORK,
  WORK_SET,
  workMinWidth,
} from "@/lib/dock";

const states = (model: Model) => PANES.map((id) => paneState(model, id));

/** The panes of the column beside the work area, top to bottom, as the layout itself nests them. */
function column(model: Model): string[] {
  const [, side] = model.getRootRow()!.getChildren();
  if (side === undefined) return [];
  const sets = side instanceof RowNode ? side.getChildren() : [side];
  return sets.map((set) => {
    expect(set).toBeInstanceOf(TabSetNode);
    const tabs = set.getChildren();
    expect(tabs).toHaveLength(1);
    return tabs[0].getId();
  });
}

/** The arrangement a start restores from `kept`, written as the browser keeps it. */
function startingFrom(kept: unknown): Model {
  localStorage.setItem(ARRANGEMENT_KEY, typeof kept === "string" ? kept : JSON.stringify(kept));
  return startingDockModel();
}

/** A model's arrangement as the browser keeps it. */
function keptOf(model: Model): Record<string, unknown> {
  keepArrangement(model);
  return JSON.parse(localStorage.getItem(ARRANGEMENT_KEY)!) as Record<string, unknown>;
}

beforeEach(() => localStorage.clear());

describe("the default arrangement", () => {
  it("holds the work tab alone, every pane closed", () => {
    const model = defaultDockModel();
    expect(model.getNodeById(WORK)).toBeDefined();
    expect(column(model)).toEqual([]);
    expect(states(model)).toEqual(["closed", "closed", "closed", "closed"]);
  });
});

describe("the right column", () => {
  it.each(PANES)("opens and closes %s as one of its rows", (id) => {
    const model = defaultDockModel();
    openPane(model, id);
    expect(paneState(model, id)).toBe("open");
    expect(column(model)).toEqual([id]);
    closePane(model, id);
    expect(paneState(model, id)).toBe("closed");
    expect(column(model)).toEqual([]);
  });

  it("holds several panes at once as rows in the top bar's order, whatever order they opened in", () => {
    const model = defaultDockModel();
    const opened: PaneId[] = [HELP, NOTIFICATIONS, LAYERS, TERMINAL];
    for (const id of opened) openPane(model, id);
    expect(column(model)).toEqual([LAYERS, TERMINAL, NOTIFICATIONS, HELP]);
    expect(openPanes(model)).toEqual([LAYERS, TERMINAL, NOTIFICATIONS, HELP]);
    closePane(model, TERMINAL);
    expect(column(model)).toEqual([LAYERS, NOTIFICATIONS, HELP]);
    openPane(model, TERMINAL);
    expect(column(model)).toEqual([LAYERS, TERMINAL, NOTIFICATIONS, HELP]);
  });

  it("gives a pane closed and opened again the share of the column's height it held", () => {
    const model = defaultDockModel();
    const opened: PaneId[] = [LAYERS, NOTIFICATIONS, HELP];
    for (const id of opened) openPane(model, id);
    const [, side] = model.getRootRow()!.getChildren();
    model.doAction(Actions.adjustWeights(side.getId(), [60, 10, 30]));
    const shares = () => {
      const [, now] = model.getRootRow()!.getChildren();
      const sets = (now as RowNode).getChildren() as TabSetNode[];
      const total = sets.reduce((sum, set) => sum + set.getWeight(), 0);
      return sets.map((set) => set.getWeight() / total);
    };

    closePane(model, LAYERS);
    openPane(model, LAYERS);
    expect(column(model)).toEqual([LAYERS, NOTIFICATIONS, HELP]);
    shares().forEach((share, i) => expect(share).toBeCloseTo([0.6, 0.1, 0.3][i]));
  });

  it("leaves an open pane open when it is opened again, and a closed one closed when closed again", () => {
    const model = defaultDockModel();
    openPane(model, TERMINAL);
    openPane(model, TERMINAL);
    expect(column(model)).toEqual([TERMINAL]);
    closePane(model, NOTIFICATIONS);
    expect(paneState(model, NOTIFICATIONS)).toBe("closed");
  });

  it("toggles a pane without touching the others", () => {
    const model = defaultDockModel();
    openPane(model, LAYERS);
    togglePane(model, HELP);
    expect(column(model)).toEqual([LAYERS, HELP]);
    togglePane(model, HELP);
    expect(column(model)).toEqual([LAYERS]);
  });

  it("keeps the work tab's node through every change", () => {
    const model = defaultDockModel();
    const work = model.getNodeById(WORK);
    for (const id of PANES) openPane(model, id);
    for (const id of PANES) closePane(model, id);
    expect(model.getNodeById(WORK)).toBe(work);
  });
});

describe("the column's width", () => {
  it("leaves the work area what the column's largest share does not take", () => {
    const model = defaultDockModel();
    boundPaneWidth(model, 1280);
    const work = model.getNodeById(WORK_SET) as TabSetNode;
    expect(work.getAttrMinWidth()).toBe(workMinWidth(1280));
    expect(workMinWidth(1280)).toBe(384);
  });

  it("changes nothing when the bound already holds", () => {
    const model = defaultDockModel();
    boundPaneWidth(model, 1280);
    const changes: number[] = [];
    model.addChangeListener(() => changes.push(1));
    boundPaneWidth(model, 1280);
    expect(changes).toEqual([]);
  });
});

describe("the arrangement kept in the browser", () => {
  it("is restored at the next start, the terminal closed", () => {
    const model = defaultDockModel();
    for (const id of PANES) openPane(model, id);
    expect(column(startingFrom(keptOf(model)))).toEqual([LAYERS, NOTIFICATIONS, HELP]);
    closePane(model, LAYERS);
    closePane(model, HELP);
    closePane(model, NOTIFICATIONS);
    expect(column(startingFrom(keptOf(model)))).toEqual([]);
  });

  const opened = () => {
    const model = defaultDockModel();
    openPane(model, NOTIFICATIONS);
    openPane(model, HELP);
    return keptOf(model);
  };
  const withColumn = (rows: unknown[]) => {
    const kept = opened();
    const layout = kept.layout as { children: Record<string, unknown>[] };
    const [work, side] = layout.children;
    return { ...kept, layout: { ...layout, children: [work, { ...side, children: rows }] } };
  };
  const row = (...ids: string[]) => ({
    type: "tabset",
    weight: 50,
    children: ids.map((id) => ({ type: "tab", id, component: id })),
  });

  it.each([
    ["a value that does not parse", "{not json"],
    ["a layout without the work tab", { ...opened(), layout: { type: "row", children: [] } }],
    [
      "a work tab set holding another tab",
      {
        ...opened(),
        layout: { type: "row", children: [row(WORK, NOTIFICATIONS)] },
      },
    ],
    ["a row of a component no factory knows", withColumn([row("chart")])],
    ["the same pane twice", withColumn([row(HELP), row(HELP)])],
    ["a row holding two panes", withColumn([row(NOTIFICATIONS, HELP)])],
    ["rows out of the column's order", withColumn([row(HELP), row(NOTIFICATIONS)])],
    ["a row whose weight is no number", withColumn([{ ...row(HELP), weight: "tall" }])],
    ["a border", { ...opened(), borders: [{ type: "border", location: "right", children: [] }] }],
    ["a sublayout", { ...opened(), subLayouts: { float: { layout: {} } } }],
  ])("starts from the default, every pane reachable, for %s", (_name, kept) => {
    const model = startingFrom(kept);
    expect(column(model)).toEqual([]);
    for (const id of PANES) {
      openPane(model, id);
      expect(paneState(model, id)).toBe("open");
    }
    expect(column(model)).toEqual([...PANES]);
  });
});
