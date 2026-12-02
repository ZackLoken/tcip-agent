import { screen } from "@testing-library/react";
import { onTestFinished, vi } from "vitest";

import { Dock } from "@/components/Dock";
import { defaultDockModel, NOTIFICATIONS, openPane } from "@/lib/dock";
import { useStore } from "@/store";

const WINDOW_RECT = {
  x: 0,
  y: 0,
  top: 0,
  left: 0,
  width: 1280,
  height: 800,
  right: 1280,
  bottom: 800,
};

/** Give every element a window's size for the docking layout: jsdom lays nothing out, and
 *  FlexLayout renders a pane only once its container measures one. */
export function measureWindow(): void {
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(WINDOW_RECT as DOMRect);
}

/** The elements of the open notifications pane that take focus, by what a person pressed to put
 *  focus there: the pane's heading, which opening the pane focuses, and the pane's own panel,
 *  which a click on its text focuses. Each answers the element once the pane is shown. */
export const PANE_FOCUS = {
  heading: () => screen.findByRole("heading", { name: "Notifications" }),
  panel: () => screen.findByRole("tabpanel", { name: "Notifications" }),
};

/** The docking layout with the notifications pane open beside an empty work area, its model made
 *  by the layout's own default and open command. Needs `measureWindow` first. */
export function dockWithNotificationsOpen() {
  const model = defaultDockModel();
  openPane(model, NOTIFICATIONS);
  return <Dock model={model} work={null} />;
}

/** Put the command row the window draws above the dock into the document for the running test,
 *  where a tab rendered without the window draws its toolbars; removed when the test finishes. */
export function mountCommandRow(): HTMLElement {
  const row = document.createElement("div");
  row.setAttribute("role", "toolbar");
  document.body.appendChild(row);
  useStore.getState().setCommandRow(row);
  onTestFinished(() => {
    useStore.getState().setCommandRow(null);
    row.remove();
  });
  return row;
}
