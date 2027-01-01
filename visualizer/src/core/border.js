// Where the phone's page ends and the wide window's begins: one number, for the styles, the viewer and every view that reads it.
// A window exactly this wide has the wide page. Until 1 January 2027 most styles had it as a phone and the code as a wide window,
// so that at 760 px the cards stood as on the one and the picture was framed for the other.
//
// This module imports nothing. A width no one has measured yet (undefined) is neither.

/** In the page's pixels: a phone's page is narrower than this. */
export const WIDE_FROM = 760;
export const isPhone = (width) => width < WIDE_FROM;
export const isWide = (width) => width >= WIDE_FROM;
/** The same two as conditions of the styles (`@media ${PHONE_PAGE} and (max-height: 540px)`), of which one always holds. */
export const PHONE_PAGE = `(width < ${WIDE_FROM}px)`;
export const WIDE_PAGE = `(width >= ${WIDE_FROM}px)`;
