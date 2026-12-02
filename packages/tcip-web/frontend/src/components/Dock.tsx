import "flexlayout-react/style/dark.css";

import { Layout, type Model, type TabNode } from "flexlayout-react";
import { type ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { HelpPane } from "@/components/HelpPane";
import { NotificationsPane } from "@/components/Notifications";
import { PaneHeader } from "@/components/PaneHeader";
import { TerminalPane } from "@/components/TerminalRail";
import { tabPanelId } from "@/components/TopBar";
import { boundPaneWidth, HELP, LAYERS, NOTIFICATIONS, TERMINAL } from "@/lib/dock";
import { useStore } from "@/store";

/** The Layers pane: its header and the element the Annotate tab draws the photo's layers into. */
function LayersPane() {
  const setLayersHost = useStore((s) => s.setLayersHost);
  return (
    <section aria-label="Layers" className="flex h-full flex-col bg-tcip-panel text-tcip-fg">
      <PaneHeader id={LAYERS} />
      <div ref={setLayersHost} className="min-h-0 flex-1 overflow-y-auto" />
    </section>
  );
}

/** The docking layout between the command row and the review row: `work` fills the work area,
 *  and beside it the right column stacks the open panes as rows, whose width the dock bounds from
 *  its own measured width. */
export function Dock({ model, work }: { model: Model; work: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState<number | null>(null);
  const factory = useCallback(
    (node: TabNode) => {
      const component = node.getComponent();
      if (component === LAYERS) return <LayersPane />;
      if (component === TERMINAL) return <TerminalPane />;
      if (component === NOTIFICATIONS) return <NotificationsPane />;
      if (component === HELP) return <HelpPane />;
      return work;
    },
    [work],
  );

  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const measure = () => setWidth(element.getBoundingClientRect().width);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (width) boundPaneWidth(model, width);
  }, [model, width]);

  return (
    <div ref={ref} className="relative isolate min-h-0 flex-1">
      <Layout model={model} factory={factory} />
    </div>
  );
}

/** Draw `children` into `row` when there is one; when they leave and nothing holds focus, as when
 *  it was among them, focus goes to the active tab's body. */
function InRow({ row, children }: { row: HTMLElement | null; children: ReactNode }) {
  useEffect(() => {
    if (!row) return;
    return () => {
      requestAnimationFrame(() => {
        if (document.activeElement !== document.body) return;
        document.getElementById(tabPanelId(useStore.getState().gui.active_tab))?.focus();
      });
    };
  }, [row]);
  return row ? createPortal(children, row) : null;
}

/** Draw `children` in the command row above the dock, where a tab's toolbars sit at the window's
 *  full width. */
export function InCommandRow({ children }: { children: ReactNode }) {
  return <InRow row={useStore((s) => s.commandRow)}>{children}</InRow>;
}

/** Draw `children` in the review row under the dock, above the status line, at the window's full
 *  width. */
export function InReviewRow({ children }: { children: ReactNode }) {
  return <InRow row={useStore((s) => s.reviewRow)}>{children}</InRow>;
}

/** Draw `children` into the Layers pane while it is open. */
export function InLayersPane({ children }: { children: ReactNode }) {
  const host = useStore((s) => s.layersHost);
  return host ? createPortal(children, host) : null;
}
