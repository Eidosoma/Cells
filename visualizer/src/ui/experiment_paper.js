import { h } from "./dom.js";

/** The published model source, shared by the experiment card and the replay. */
export function experimentPaper(paper) {
  if (!paper?.title || !/^10\.\d{4,9}\/[\w.()/;:-]+$/i.test(paper.doi || "")) return null;
  return h("div", { class: "experiment-paper" },
    h("span", { class: "experiment-paper-label" }, paper.venue ? `Model source · ${paper.venue}` : "Model source"),
    h("a", { href: `https://doi.org/${paper.doi}`, target: "_blank", rel: "noopener noreferrer" }, paper.title)
  );
}
