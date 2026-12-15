// A small DOM stand-in: runs the NBA page's script from a built page and clicks through every
// day, game and stat and opens every player. Usage: node sitepage_dom.js <page.html>
// Prints one JSON line: {errors, cards, details, lines, over_cells, over_notes, out_rows,
// out_with_range, legend, status}.
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*)<\/script>/)[1];

class El {
  constructor(tag) {
    this.tag = tag; this.children = []; this.className = ""; this.dataset = {};
    this.style = {}; this.attrs = {}; this.listeners = {}; this._text = ""; this.open = false;
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  appendChild(c) { this.children.push(c); return c; }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(t, f) { this.listeners[t] = f; }
  click() { if (this.listeners.click) this.listeners.click(); }
  walk(f) { f(this); this.children.slice().forEach((c) => c.walk(f)); }
}
const byId = {};
const doc = {
  createElement: (t) => new El(t),
  createTextNode: (t) => { const e = new El("#text"); e._text = t; return e; },
  getElementById: (id) => (byId[id] = byId[id] || new El("div")),
  querySelectorAll: (sel) => {
    const host = byId[sel.split(" ")[0].slice(1)];
    return host ? host.children : [];
  },
};
const errors = [];
global.document = doc;
global.matchMedia = () => ({ matches: true });
// the script's top-level vars are local to the Function: return its state
const probe = script + "\n;return {state: state, DATA: DATA, STATS: STATS, render: render};";
let api;
try { api = new Function(probe)(); } catch (e) { errors.push("init2: " + e.message); }
let cards = 0, details = 0, outWithRange = 0;
const outRows = new Set();
const seen = new Set();
const overCells = new Set(), overNotes = new Set();
function allButtons(root, cls) {
  const out = [];
  root.walk((n) => { if (n.tag === "button" && n.className.split(" ").includes(cls)) out.push(n); });
  return out;
}
if (api) {
  const days = [...new Set(api.DATA.games.map((g) => g.date))];
  for (const d of days) for (const g of api.DATA.games.filter((x) => x.date === d)) {
    for (const s of api.STATS) {
      try {
        api.state.day = d; api.state.game = g.id; api.state.stat = s.k; api.state.open = {};
        api.state.more = {}; api.state.more[g.id] = true; api.render();
        cards += byId["games"].children.length;
        byId["games"].walk((n) => { if (n.className === "lines-note") seen.add(n.textContent); });
        const rows = allButtons(byId["games"], "row");
        rows.forEach((r) => r.click());
        byId["games"].walk((n) => { if (n.className === "detail") details++; });
        byId["games"].walk((n) => {
          if (n.tag === "td" && /^Over .*: books /.test(n.textContent)) overCells.add(n.textContent);
          if (n.tag === "p" && n.textContent.startsWith("Chance of going over:")) overNotes.add(n.textContent);
        });
        // a player listed out: the row holds his name and the report's word only, and the
        // opened detail of an NBA-report out holds no table
        byId["games"].walk((n) => {
          if (n.tag === "button" && n.className === "row out") {
            outRows.add(n.textContent);
            n.walk((c) => { if (/vals|bar|midv/.test(c.className)) outWithRange++; });
          }
          if (n.className === "detail" && n.textContent.includes("No range is shown")) {
            n.walk((c) => { if (c.tag === "table") outWithRange++; });
          }
        });
      } catch (e) { errors.push(d + " " + g.id + " " + s.k + ": " + e.message); }
    }
  }
}
const games = byId["games"];
const lines = [...seen];
console.log(JSON.stringify({ errors, cards, details, lines,
  over_cells: [...overCells].sort(), over_notes: [...overNotes],
  out_rows: [...outRows], out_with_range: outWithRange,
  legend: byId["legend"] ? byId["legend"].textContent : "",
  status: byId["status"] ? byId["status"].textContent : "" }));
