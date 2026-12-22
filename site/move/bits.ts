// The few lines of page both ends of the move share: one heading, some words, and what to press. Plain elements and
// textContent, so nothing that was saved or sent can ever be read as HTML.

export const el = <K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...children: (Node | string)[]) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

export function show(title: string, words: string, ...actions: HTMLElement[]) {
  const heading = el("h1", { tabIndex: -1 }, title);
  document.getElementById("page")!.replaceChildren(heading, el("p", {}, words), ...(actions.length ? [el("div", { className: "actions" }, ...actions)] : []));
  heading.focus({ preventScroll: true });
}

export const get = (key: string) => {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null; // a browser that keeps nothing has nothing to bring
  }
};
