import { h } from "./dom.js";

export function paperUrl(paper) {
  return /^10\.\d{4,9}\/[\w.()/;:-]+$/i.test(paper?.doi || "") ? `https://doi.org/${paper.doi}` : null;
}

/** The published model source, shared by the experiment card and the replay. */
export function experimentPaper(paper) {
  const url = paperUrl(paper);
  if (!paper?.title || !url) return null;
  return h("div", { class: "experiment-paper" },
    h("span", { class: "experiment-paper-label" }, paper.venue ? `Model source · ${paper.venue}` : "Model source"),
    h("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, paper.title),
    paper.byline ? h("span", { class: "experiment-paper-byline" }, paper.byline) : null
  );
}
