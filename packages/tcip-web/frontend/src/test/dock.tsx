import { screen } from "@testing-library/react";
import { onTestFinished, vi } from "vitest";

import { Dock } from "@/components/Dock";
import { closePane, defaultDockModel, NOTIFICATIONS, openPane, PANES } from "@/lib/dock";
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

/** Close every pane of the store's own arrangement through the layout's close command, and want
 *  the Layers pane again, as a page starts. */
export function closeEveryPane(): void {
  const { dockModel } = useStore.getState();
  for (const id of PANES) closePane(dockModel, id);
  useStore.setState({ layersWanted: true });
}

/** The elements of the open notifications pane that take focus, by what a person pressed to put
 *  focus there: the pane's heading, which opening the pane focuses, and the layout's panel holding
 *  the pane, which a click on its text focuses. Each answers the element once the pane is shown. */
export const PANE_FOCUS = {
  heading: () => screen.findByRole("heading", { name: "Notifications" }),
  panel: async () =>
    (await screen.findByRole("region", { name: "Notifications" })).closest<HTMLElement>(
      '[role="tabpanel"]',
    )!,
};

/** The docking layout with the notifications pane open beside an empty work area, its model made
 *  by the layout's own default and open command. Needs `measureWindow` first. */
export function dockWithNotificationsOpen() {
  const model = defaultDockModel();
  openPane(model, NOTIFICATIONS);
  return <Dock model={model} work={null} />;
}

/** Put `element` into the document as the store's row `set` names for the running test, where a
 *  tab rendered without the window draws into it; removed when the test finishes. */
function mountRow(set: (row: HTMLElement | null) => void, element: HTMLElement): HTMLElement {
  document.body.appendChild(element);
  set(element);
  onTestFinished(() => {
    set(null);
    element.remove();
  });
  return element;
}

/** Put the command row the window draws above the dock into the document for the running test. */
export function mountCommandRow(): HTMLElement {
  const row = document.createElement("div");
  row.setAttribute("role", "toolbar");
  return mountRow(useStore.getState().setCommandRow, row);
}

/** Put the review row the window draws under the dock into the document for the running test. */
export function mountReviewRow(): HTMLElement {
  const row = document.createElement("div");
  row.setAttribute("role", "toolbar");
  row.setAttribute("aria-label", "Review");
  return mountRow(useStore.getState().setReviewRow, row);
}

/** Put the Layers pane's host into the document for the running test, as the open pane holds it. */
export function mountLayersHost(): HTMLElement {
  const host = document.createElement("section");
  host.setAttribute("aria-label", "Layers");
  return mountRow(useStore.getState().setLayersHost, host);
}
