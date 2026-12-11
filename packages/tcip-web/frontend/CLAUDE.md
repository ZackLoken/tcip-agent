# packages/tcip-web/frontend

Every screen also follows "What a user meets at the screen" in `packages/tcip-web/CLAUDE.md`.

## The label editor

- The label editor saves the one label shape, the per-image label document, through
  `POST /api/annotate/labels`, and offers no choice of label format.

## The window's layout

The layout follows ArcGIS Pro's patterns and never its artwork. The look is the Savanna
Institute's: its colors and fonts are the tokens in `src/index.css`, and its logos are in
`public/assets/`. Each rule below is judged by what a user can do at the screen.

### The work area

- The work in hand (the canvas, a chart, a table or a form) keeps the room it needs.
- Supporting tools sit around the work in hand without covering it, unless the user opens one
  over it.
- The notifications button is in the top bar.
- The status line holds the active view's readouts (its zoom, the pointer's position, whether it
  holds unsaved work) and never a message.

### Commands

- Prefer nesting related commands into one control (a menu, a split button, a gallery) where the
  grouping is natural, and fold a group's rarer commands into its own menu.
- A command has one home, on a command bar tab or on the pane or view it acts on. A shortcut or a
  context menu may reach it too.
- A contextual group shows while its object or mode is active (a selected box, a staged set, a
  running job, an editing mode) and leaves with it.
- A command that cannot run now is shown disabled, and its reason is reachable from the keyboard
  as well as on hover.

### Panes

- A supporting pane can be closed and reopened from a command, minimized to a strip on its edge
  from which it opens over the work area, tabbed with another pane, and docked or floated.
- The arrangement a user makes is kept in their browser, and one command restores the default. A
  restored arrangement never leaves a pane off the screen.
- Hiding a pane, resetting the arrangement and discarding work are three actions, and none
  performs another. Hiding or moving the agent's terminal never ends its session, and moving or
  resizing a pane keeps the canvas's edits, selection and view.
- Every pane operation is reachable without dragging.
- A pane docks through `flexlayout-react`, themed with the app's tokens. The app's own code over
  it only saves and restores its model and offers the reopen and reset commands.
- When the window is small or zoomed, every control, the notifications area and each way back to
  a closed or minimized pane stay reachable.

### Help

- Explanation a user needs to fill a control stays where "What a user meets at the screen" puts
  it.
- Other explanation sits behind a tooltip or in the help pane, never as standing prose beside the
  work.
- The help pane docks, closes and reopens like any supporting pane, and there is no separate help
  overlay.

### Notifications

- One notifications area, opened from the top bar's button, keeps the history of what the
  application tells a user about its state or an error: a failed request, a background job's end,
  a lasting condition such as a lost connection, and every refusal.
- A refusal is still written where "What a user meets at the screen" puts it, and the area
  records the same message from the one source that says it.
- Each entry holds its kind, its context, its time, its sentence and any action it offers, and is
  dismissable, as "What a user meets at the screen" requires.
- No message pops up, and none leaves on a timer.
- The button shows how many entries are new and whether a lasting condition holds.
- An entry whose cause has ended stays listed and says so. Its producer tells the area when that
  cause ends.
