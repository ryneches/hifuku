// @vitest-environment happy-dom
// The commands of the application page (docs/app/commands.js) on a page that
// holds no data, with fake dependencies.
import { expect, test } from "vitest";
import { createCommands } from "../../docs/app/commands.js";
import { initialState } from "../../docs/app/lifecycle.js";
import { Session } from "../../docs/app/session.js";
import { SurveyStore } from "../../docs/app/store.js";

test("the page opens with the quartet metric selected", () => {
  const commands = createCommands({
    page: () => ({ state: initialState(), dispatch: () => {} }),
    nav: () => ({ dataset: null, shown: null, built: null }),
    store: new SurveyStore(),
    shown: () => ({ framework: null, session: new Session() }),
    progress: document.createElement("div"),
    run: { toggle: document.createElement("button"), lock: () => {}, draw: () => {} },
    showSurveys: () => {},
  });
  expect(commands.metric.value).toBe("quartet");
});
