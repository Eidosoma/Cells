import { h } from "./dom.js";

export function paperUrl(paper) {
  return /^10\.\d{4,9}\/[\w.()/;:-]+$/i.test(paper?.doi || "") ? `https://doi.org/${paper.doi}` : null;
}

/**
 * The model source in few words, for a picture that has little room for it: what it is and where it stands, and its authors
 * as the link to it. Its title is said in full where there is room (experimentPaper: the card's detail and sources), and
 * in the link's title here.
 */
export function experimentCredit(paper) {
  const url = paperUrl(paper);
  if (!paper?.title || !url) return null;
  // In a line the two parts run on, with a dot between them; in a column they stand one over the other. Where a line has no
  // room for its venue, the venue may be left to the card (a class of the picture's, `.experiment-credit-venue`).
  return h("div", { class: "experiment-paper experiment-credit" },
    h("span", { class: "experiment-paper-label" }, "Model source", paper.venue ? h("span", { class: "experiment-credit-venue" }, ` · ${paper.venue}`) : null),
    h("span", { class: "experiment-credit-dot", "aria-hidden": "true" }, " · "),
    h("a", { href: url, target: "_blank", rel: "noopener noreferrer", title: paper.title }, paper.byline || paper.title)
  );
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
