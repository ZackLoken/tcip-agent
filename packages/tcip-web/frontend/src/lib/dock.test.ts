import { Actions, BorderNode, DockLocation, type Model } from "flexlayout-react";
import { beforeEach, describe, expect, it } from "vitest";

import {
  ARRANGEMENT_KEY,
  boundPaneWidth,
  closePane,
  defaultDockModel,
  keepArrangement,
  minimizePane,
  NOTIFICATIONS,
  openPane,
  PANE_MIN_WIDTH,
  PANES,
  paneState,
  resetDockModel,
  startingDockModel,
  TERMINAL,
  togglePane,
  WORK,
} from "@/lib/dock";

function rightBorder(model: Model): BorderNode {
  let found: BorderNode | undefined;
  model.visitNodes((node) => {
    if (node instanceof BorderNode && node.getLocation() === DockLocation.RIGHT) found = node;
  });
  return found!;
}

const states = (model: Model) => PANES.map((id) => paneState(model, id));

/** The arrangement a start in a window `width` pixels wide restores from `kept`, written as the
 *  browser keeps it. */
function startingFrom(kept: unknown, width = 1280): Model {
  localStorage.setItem(ARRANGEMENT_KEY, typeof kept === "string" ? kept : JSON.stringify(kept));
  return startingDockModel(width);
}

/** A model's arrangement as the browser keeps it. */
function keptOf(model: Model): Record<string, unknown> {
  keepArrangement(model);
  return JSON.parse(localStorage.getItem(ARRANGEMENT_KEY)!) as Record<string, unknown>;
}

beforeEach(() => localStorage.clear());

describe("the default arrangement", () => {
  it("holds the work tab and a right border of type split, and no pane", () => {
    const model = defaultDockModel();
    expect(model.getNodeById(WORK)).toBeDefined();
    expect(rightBorder(model).getBorderType()).toBe("split");
    expect(rightBorder(model).getTabNodes()).toEqual([]);
    expect(states(model)).toEqual(["closed", "closed"]);
  });
});

describe("each pane command is one model change that paneState answers", () => {
  it.each(PANES)("opens, minimizes and closes %s", (id) => {
    const model = defaultDockModel();
    const changes: number[] = [];
    model.addChangeListener(() => changes.push(changes.length));

    openPane(model, id);
    expect(paneState(model, id)).toBe("open");
    minimizePane(model, id);
    expect(paneState(model, id)).toBe("minimized");
    openPane(model, id);
    expect(paneState(model, id)).toBe("open");
    closePane(model, id);
    expect(paneState(model, id)).toBe("closed");
    expect(changes).toHaveLength(4);
  });

  it("leaves an open pane open when it is opened again, and a closed one closed when closed again", () => {
    const model = defaultDockModel();
    openPane(model, TERMINAL);
    openPane(model, TERMINAL);
    expect(paneState(model, TERMINAL)).toBe("open");
    closePane(model, NOTIFICATIONS);
    minimizePane(model, NOTIFICATIONS);
    expect(paneState(model, NOTIFICATIONS)).toBe("closed");
  });

  it("tabs the two panes in the right border, one shown at a time", () => {
    const model = defaultDockModel();
    openPane(model, TERMINAL);
    openPane(model, NOTIFICATIONS);
    expect(states(model)).toEqual(["minimized", "open"]);
    expect(
      rightBorder(model)
        .getTabNodes()
        .map((tab) => tab.getId()),
    ).toEqual([TERMINAL, NOTIFICATIONS]);
    togglePane(model, TERMINAL);
    expect(states(model)).toEqual(["open", "minimized"]);
    togglePane(model, TERMINAL);
    expect(states(model)).toEqual(["minimized", "minimized"]);
  });
});

describe("Reset layout", () => {
  it("yields the default arrangement, keeping the work tab's node", () => {
    const model = defaultDockModel();
    openPane(model, TERMINAL);
    openPane(model, NOTIFICATIONS);
    const reset = resetDockModel(model);
    expect(states(reset)).toEqual(["closed", "closed"]);
    expect(reset.getNodeById(WORK)).toBeDefined();
    expect(reset.toJson()).toEqual({
      ...defaultDockModel().toJson(),
      layout: reset.toJson().layout,
    });
  });
});

describe("a pane's width", () => {
  it("is bounded from the dock's measured width, leaving the work area the rest", () => {
    const model = defaultDockModel();
    boundPaneWidth(model, 1280);
    expect([rightBorder(model).getMinSize(), rightBorder(model).getMaxSize()]).toEqual([
      PANE_MIN_WIDTH,
      896,
    ]);
    model.doAction(Actions.updateNodeAttributes(rightBorder(model).getId(), { size: 880 }));
    boundPaneWidth(model, 900);
    expect(rightBorder(model).getSize()).toBe(630);
    expect(rightBorder(model).getMaxSize()).toBe(630);
  });

  it("changes nothing when the bounds already hold", () => {
    const model = defaultDockModel();
    boundPaneWidth(model, 1280);
    const changes: number[] = [];
    model.addChangeListener(() => changes.push(1));
    boundPaneWidth(model, 1280);
    expect(changes).toEqual([]);
  });
});

describe("the arrangement kept in the browser", () => {
  it("is restored at the next start, the terminal minimized", () => {
    const model = defaultDockModel();
    openPane(model, NOTIFICATIONS);
    openPane(model, TERMINAL);
    expect(states(startingFrom(keptOf(model)))).toEqual(["minimized", "minimized"]);

    togglePane(model, NOTIFICATIONS);
    expect(states(startingFrom(keptOf(model)))).toEqual(["minimized", "open"]);
  });

  const opened = () => {
    const model = defaultDockModel();
    openPane(model, NOTIFICATIONS);
    return keptOf(model);
  };
  const withBorder = (change: Record<string, unknown>) => {
    const kept = opened();
    const [border] = kept.borders as Record<string, unknown>[];
    return { ...kept, borders: [{ ...border, ...change }] };
  };
  const tab = (id: string) => ({ type: "tab", id, component: id });

  it.each([
    ["a value that does not parse", "{not json"],
    ["a layout without the work tab", { ...opened(), layout: { type: "row", children: [] } }],
    [
      "a layout holding another tab",
      {
        ...opened(),
        layout: {
          type: "row",
          children: [{ type: "tabset", children: [tab(WORK), tab(NOTIFICATIONS)] }],
        },
      },
    ],
    ["a pane of a component no factory knows", withBorder({ children: [tab("chart")] })],
    ["the same pane twice", withBorder({ children: [tab(TERMINAL), tab(TERMINAL)] })],
    ["a hidden border", withBorder({ show: false })],
    ["an overlay border", withBorder({ borderType: "overlay" })],
    ["a border on another edge", withBorder({ location: "left" })],
    ["a sublayout", { ...opened(), subLayouts: { float: { layout: {} } } }],
    ["a size that is no number", withBorder({ size: "wide" })],
    ["a size outside the window's bounds", withBorder({ size: 2000 })],
  ])("starts from the default, every pane reachable, for %s", (_name, kept) => {
    const model = startingFrom(kept);
    expect(model.toJson()).toEqual({
      ...defaultDockModel().toJson(),
      layout: model.toJson().layout,
    });
    for (const id of PANES) {
      openPane(model, id);
      expect(paneState(model, id)).toBe("open");
    }
  });
});
