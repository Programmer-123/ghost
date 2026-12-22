// The pages as plain HTML, drawn once when the static site is built (scripts/build-coach-site.mjs). Nothing in the page
// itself imports this.

import { renderToStaticMarkup } from "react-dom/server";
import { CoachApp } from "../coach/coach-app";
import type { PageId } from "./pages";

export { LINKS, LINK_IDS, PAGES, PAGE_IDS } from "./pages";
export const draw = (at: PageId): string => renderToStaticMarkup(<CoachApp at={at} />);
