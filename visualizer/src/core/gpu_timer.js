// The graphics card's own time for a frame, where the browser tells it (EXT_disjoint_timer_query_webgl2; Chromium has it, and may
// withhold it). Asked for only while it can decide something (Quality.timing, src/core/quality.js), one frame at a time: the
// answer comes some frames later, and is void where the card was disturbed meanwhile.

export class GpuTimer {
  constructor(gl) {
    this.gl = gl;
    this.extension = gl?.getExtension?.("EXT_disjoint_timer_query_webgl2") || null;
    this.query = null; // the one asked for
    this.open = false; // whether its frame is being drawn
  }

  get available() {
    return Boolean(this.extension && this.gl.createQuery);
  }

  /** Before a frame is drawn. */
  begin() {
    if (!this.available || this.query || this.gl.isContextLost()) return;
    this.query = this.gl.createQuery();
    this.open = Boolean(this.query);
    if (this.open) this.gl.beginQuery(this.extension.TIME_ELAPSED_EXT, this.query);
  }

  /** After it is drawn. */
  end() {
    if (!this.open) return;
    this.open = false;
    this.gl.endQuery(this.extension.TIME_ELAPSED_EXT);
  }

  /** The time of the frame asked for, in milliseconds, once it is known; else null. */
  read() {
    const { gl, query } = this;
    if (!query || this.open || !gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE)) return null;
    const void_ = gl.getParameter(this.extension.GPU_DISJOINT_EXT);
    const nanoseconds = void_ ? 0 : gl.getQueryParameter(query, gl.QUERY_RESULT);
    this.forget();
    return nanoseconds > 0 ? nanoseconds / 1e6 : null;
  }

  forget() {
    if (this.query) this.gl.deleteQuery(this.query);
    this.query = null;
    this.open = false;
  }
}
