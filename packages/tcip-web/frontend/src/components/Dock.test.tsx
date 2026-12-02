import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Dock } from "@/components/Dock";
import {
  closePane,
  defaultDockModel,
  HELP,
  LAYERS,
  NOTIFICATIONS,
  openPane,
  type PaneId,
  workMinWidth,
} from "@/lib/dock";
import { dockWithNotificationsOpen, measureWindow, PANE_FOCUS } from "@/test/dock";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("Dock with the notifications pane open", () => {
  beforeEach(measureWindow);

  // jsdom computes no stacking: a modal painting above the open pane is read in a browser.
  it("holds the layout and its pane beside the work area in one isolated stacking layer", async () => {
    const { container } = render(dockWithNotificationsOpen());
    const pane = await PANE_FOCUS.panel();

    const dock = container.firstElementChild as HTMLElement;
    expect(dock).toHaveClass("isolate");
    expect(dock).toContainElement(pane);
  });

  it("keeps the work area the width the column's largest share leaves it", async () => {
    const { container } = render(dockWithNotificationsOpen());
    await PANE_FOCUS.panel();
    const [work] = container.querySelectorAll<HTMLElement>(".flexlayout__tabset_container");
    expect(work.style.minWidth).toBe(`${workMinWidth(1280)}px`);
    expect(screen.getByRole("separator")).toHaveAttribute("aria-orientation", "vertical");
  });

  it("keeps the work area's element when a pane closes", async () => {
    const model = defaultDockModel();
    openPane(model, NOTIFICATIONS);
    const work = <p>the work in hand</p>;
    render(<Dock model={model} work={work} />);
    const before = await screen.findByText("the work in hand");
    act(() => closePane(model, NOTIFICATIONS));
    expect(screen.getByText("the work in hand")).toBe(before);
    expect(screen.queryByRole("region", { name: "Notifications" })).not.toBeInTheDocument();
  });
});

describe("Dock with every pane open", () => {
  beforeEach(measureWindow);

  // The terminal's row draws once it is first shown and is read with its session in TerminalRail's.
  it("stacks the panes as rows of one column, each with its heading and close command, a splitter between each two", async () => {
    const model = defaultDockModel();
    const opened: PaneId[] = [HELP, LAYERS, NOTIFICATIONS];
    for (const id of opened) openPane(model, id);
    render(<Dock model={model} work={null} />);
    for (const name of ["Layers", "Notifications", "Help"]) {
      expect(await screen.findByRole("heading", { name })).toBeInTheDocument();
      expect(
        screen.getByRole("button", { name: `Close ${name.toLowerCase()}` }),
      ).toBeInTheDocument();
    }
    const splitters = screen.getAllByRole("separator");
    expect(splitters.map((s) => s.getAttribute("aria-orientation"))).toEqual([
      "vertical",
      "horizontal",
      "horizontal",
    ]);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
