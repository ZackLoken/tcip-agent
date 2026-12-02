import { useEffect, useRef } from "react";

import { Dock } from "@/components/Dock";
import { NotificationsButton, NotificationsLiveRegion } from "@/components/Notifications";
import { ProjectPicker } from "@/components/ProjectPicker";
import { StatusBar } from "@/components/StatusBar";
import { tabButtonId, TopBar } from "@/components/TopBar";
import { attachCtrlWheelGuard } from "@/lib/ctrlWheelGuard";
import { closePane, focusPane, LAYERS, NOTIFICATIONS, openPane, paneState } from "@/lib/dock";
import { ProjectShell } from "@/ProjectShell";
import { useStore } from "@/store";
import { selectAnnotatorNamed } from "@/store/slices/user";

/** The one admission point: the project shell (state socket, panel events, tab sync, session end
 *  and tabs) mounts only while the person's name is committed; until then the work area holds the
 *  project picker alone. */
function Work() {
  const annotatorNamed = useStore(selectAnnotatorNamed);
  return (
    <div className="flex h-full flex-col">
      {annotatorNamed ? <ProjectShell /> : <ProjectPicker />}
    </div>
  );
}

/** The window, top to bottom: the top bar; while the person is named, the command row the active
 *  tab draws its toolbars in; the docking layout, whose work area is the shell or the picker and
 *  whose right column stacks the open panes; and, while the person is named, the review row the
 *  Annotate tab draws its review strip in and the status line. The Layers pane is open while
 *  Annotate is shown and the person has not closed it. The notifications host (the top bar's
 *  button, the area's pane and the live region) is shared by every screen. */
function App() {
  const annotatorNamed = useStore(selectAnnotatorNamed);
  const activeTab = useStore((s) => s.gui.active_tab);
  const model = useStore((s) => s.dockModel);
  const open = useStore((s) => paneState(s.dockModel, NOTIFICATIONS) === "open");
  const layersWanted = useStore((s) => s.layersWanted);
  const setCommandRow = useStore((s) => s.setCommandRow);
  const setReviewRow = useStore((s) => s.setReviewRow);
  const togglePaneShown = useStore((s) => s.togglePaneShown);
  const button = useRef<HTMLButtonElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  // A job told again keeps the count of listed entries and takes the newest id.
  const newest = useStore((s) => s.notifications.at(-1)?.id);
  const markSeen = useStore((s) => s.markNotificationsSeen);
  // The Annotate tab shows the picker while no capture is selected, which has no layers.
  const annotating = useStore(
    (s) => selectAnnotatorNamed(s) && s.gui.active_tab === "annotate" && s.gui.dataset !== null,
  );

  useEffect(() => {
    if (open) markSeen();
  }, [open, newest, markSeen]);

  useEffect(() => {
    if (annotating && layersWanted) openPane(model, LAYERS);
    else closePane(model, LAYERS);
  }, [model, annotating, layersWanted]);

  // Closing the area from its own header removes the control that held focus.
  const wasOpen = useRef(open);
  useEffect(() => {
    if (wasOpen.current && !open) {
      requestAnimationFrame(() => {
        if (document.activeElement === document.body) button.current?.focus();
      });
    }
    wasOpen.current = open;
  }, [open]);

  // Browser ctrl+wheel zoom stays off inside the app; an iframe-embedded tool (TensorBoard)
  // receives wheel events inside its own document and keeps it.
  useEffect(() => {
    if (!rootRef.current) return;
    return attachCtrlWheelGuard(rootRef.current);
  }, []);

  function toggle() {
    togglePaneShown(NOTIFICATIONS);
    if (paneState(model, NOTIFICATIONS) === "open") focusPane(NOTIFICATIONS);
  }

  return (
    <div ref={rootRef} className="h-full flex flex-col bg-tcip-bg text-tcip-fg">
      <TopBar notifications={<NotificationsButton ref={button} open={open} onToggle={toggle} />} />
      {annotatorNamed && (
        <div
          ref={setCommandRow}
          role="toolbar"
          aria-labelledby={tabButtonId(activeTab)}
          className="relative z-10 shrink-0 empty:hidden"
        />
      )}
      <Dock model={model} work={<Work />} />
      {annotatorNamed && (
        <div
          ref={setReviewRow}
          role="toolbar"
          aria-label="Review"
          className="relative z-10 shrink-0 empty:hidden"
        />
      )}
      {annotatorNamed && <StatusBar />}
      <NotificationsLiveRegion />
    </div>
  );
}

export default App;
