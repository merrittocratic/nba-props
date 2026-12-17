// node --test site/query-worker/test
// The lookup, the spec check and the Worker's handler with the network replaced.

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { handle, wakeModels } from "../src/index.js";
import { NICKNAMES } from "../src/nicknames.js";
import {
  GAP_NOTE,
  SPEC_SCHEMA,
  STATUS_NOTE,
  TEXT,
  WHAT_IF_BARE,
  WHAT_IF_NOTE,
  checkSpec,
  looksWhatIf,
  prefilter,
  reply,
  run,
} from "../src/query.js";

function player(n, t, g, pts, extra = {}) {
  return {
    n,
    t,
    g,
    s: {
      pts,
      reb: [2, 3, 5, 6, 8],
      ast: [1, 2, 3, 5, 6],
      fg3m: [0, 0, 1, 2, 3],
      pr: [10, 14, 20, 26, 32],
      pra: [12, 16, 23, 30, 37],
      min: [24, 28, 32, 35, 38],
    },
    c: { c20: pts[2] / 40, c30: pts[2] / 80, r10: 0.1, a10: 0.05, t3: 0.2, dd: 0.12, td: 0.001 },
    ...extra,
  };
}

const DATA = {
  as_of: "2026-12-14",
  built: "2026-12-14 20:25 UTC",
  games: [
    { id: "g1", date: "2026-12-14", tip: "Mon 2026-12-14 19:30", home: "Miami Heat", away: "Utah Jazz" },
    { id: "g2", date: "2026-12-14", tip: "Mon 2026-12-14 22:00", home: "Los Angeles Lakers", away: "LA Clippers" },
    { id: "g3", date: "2026-12-15", tip: "Tue 2026-12-15 19:00", home: "Boston Celtics", away: "Miami Heat" },
  ],
  players: [
    player("Al Alpha", "Miami Heat", "g1", [14, 19, 25, 31, 38], { m: { pts: [24.5, 8, 24.5, 24.5] } }),
    player("Ben Beta", "Utah Jazz", "g1", [9, 13, 17, 22, 28], { m: { pts: [20.5, 7, 20.5, 20.5] } }),
    player("Cy Gamma", "Los Angeles Lakers", "g2", [18, 23, 29, 35, 44], { m: { pts: [27.5, 9, 27.5, 27.5] } }),
    player("Dee Delta", "LA Clippers", "g2", [20, 25, 31, 36, 41], {
      inj: { st: "Out", rs: "Out", out: true },
      m: { pts: [19.5, 9, 19.5, 19.5] },
    }),
    player("Ed Gamma", "LA Clippers", "g2", [4, 6, 9, 12, 16]),
    player("Fay Tomorrow", "Boston Celtics", "g3", [22, 27, 33, 39, 46]),
  ],
};

// a model told to rest by one test (a 429) must not still be resting in the next
beforeEach(() => wakeModels());

const spec = (o) => checkSpec({ kind: "rank", stat: "none", by: "none", order: "desc", players: [], teams: [], limit: 5, ...o });

test("the schema is strict: every field required and no others allowed", () => {
  assert.equal(SPEC_SCHEMA.additionalProperties, false);
  assert.deepEqual([...SPEC_SCHEMA.required].sort(), Object.keys(SPEC_SCHEMA.properties).sort());
});

test("a rank reads tonight's games, in order, and leaves out a player listed out", () => {
  const r = run(spec({ stat: "pts", by: "middle", limit: 3 }), DATA);
  assert.equal(r.ok, true);
  assert.equal(r.title, "Highest middle estimate, points");
  // Dee Delta (31, listed Out) and Fay Tomorrow (33, tomorrow's game) are not in it
  assert.deepEqual(r.tables[0].rows, [
    ["Cy Gamma", "Lakers", "29", "18 to 44"],
    ["Al Alpha", "Heat", "25", "14 to 38"],
    ["Ben Beta", "Jazz", "17", "9 to 28"],
  ]);
  assert.match(r.note, /2026-12-14/);
});

test("every number in an answer is a number in the data", () => {
  const nums = new Set();
  for (const p of DATA.players) {
    for (const q of Object.values(p.s)) q.forEach((v) => nums.add(String(v)));
    for (const v of Object.values(p.c)) nums.add(String(Math.round(v * 100)));
    for (const [k, m] of Object.entries(p.m || {})) {
      m.forEach((v) => nums.add(String(v))); // the average line, the books, the lowest, the highest
      // and one figure worked out from two of them: our middle minus the average line
      nums.add(Math.abs(Math.round((p.s[k][2] - m[0]) * 10) / 10).toFixed(1));
    }
  }
  const specs = [
    spec({ stat: "reb", by: "high" }),
    spec({ by: "dd", limit: 10 }),
    spec({ stat: "pts", by: "spread", order: "asc" }),
    checkSpec({ kind: "player", stat: "none", by: "none", order: "desc", players: ["Al Alpha"], teams: [], limit: 1 }),
  ];
  for (const s of specs) {
    const r = run(s, DATA);
    assert.equal(r.ok, true);
    for (const t of r.tables) {
      for (const row of t.rows) {
        for (const cell of row.slice(t.columns[0] === "Player" ? 2 : 1)) {
          for (const n of cell.match(/\d+(\.\d+)?/g) || []) assert.ok(nums.has(n), `${n} in "${cell}"`);
        }
      }
    }
  }
});

test("a chance rank shows percentages; a spread rank can run narrowest first", () => {
  const c = run(spec({ by: "c30", limit: 1 }), DATA);
  assert.equal(c.title, "Best chance of 30 or more points");
  assert.deepEqual(c.tables[0].rows, [["Cy Gamma", "Lakers", "36%"]]);
  const s = run(spec({ stat: "pts", by: "spread", order: "asc", limit: 1 }), DATA);
  assert.equal(s.title, "Narrowest range, points");
  assert.equal(s.tables[0].rows[0][0], "Ed Gamma");
});

test("a team filter picks that team's next game day; a city with two teams is not guessed", () => {
  const r = run(spec({ stat: "pts", by: "middle", teams: ["Celtics"] }), DATA);
  assert.deepEqual(r.tables[0].rows.map((x) => x[0]), ["Fay Tomorrow"]);
  assert.match(r.title, /\(Celtics\)$/);
  assert.equal(run(spec({ teams: ["LA"] }), DATA).ok, true); // "la" matches only "LA Clippers" by word
  assert.equal(run(spec({ teams: ["Los Angeles Lakers"] }), DATA).tables[0].rows[0][0], "Cy Gamma");
  assert.deepEqual(reply(run(spec({ teams: ["Knicks"] }), DATA)), { ok: false, code: "not_found", message: TEXT.not_found });
});

test("a player question: full name, unique surname, shared surname, listed out", () => {
  const one = (name, stat = "none") =>
    run(checkSpec({ kind: "player", stat, by: "none", order: "desc", players: [name], teams: [], limit: 1 }), DATA);
  const a = one("al alpha");
  assert.equal(a.title, "Our ranges for Al Alpha");
  assert.deepEqual(a.tables[0].rows[0], ["Points", "25", "14 to 38", "24.5", "+0.5", "24.5 (8 books)"]);
  assert.equal(a.tables[0].rows.at(-1)[3], ""); // no line for minutes
  assert.equal(a.tables[1].caption, "Al Alpha, Heat: chances");
  assert.equal(one("Beta", "pts").tables.length, 1);
  assert.deepEqual(one("Beta", "pts").tables[0].rows, [["Points", "17", "9 to 28", "20.5", "-3.5", "20.5 (7 books)"]]);
  assert.equal(one("Ed Gamma", "pts").tables[0].rows[0][3], "none posted");
  // the lowest and highest posted line, with the count of books and no book's name
  const wide = { ...DATA, players: [player("Zed Omega", "Utah Jazz", "g1", [9, 13, 17, 22, 28], { m: { pts: [17.3, 6, 16.5, 17.5] } })] };
  const z = run(spec({ kind: "player", players: ["Zed Omega"], stat: "pts", by: "none", order: "none" }), wide);
  assert.deepEqual(z.tables[0].rows[0].slice(3), ["17.3", "-0.3", "16.5 to 17.5 (6 books)"]);
  // a table with a line carries the comparison's fixed note; one without a line does not
  assert.ok(z.note.startsWith(GAP_NOTE));
  assert.ok(!one("Ed Gamma", "pts").note.includes("not a pick"));
  assert.equal(z.tables[0].caption, "Zed Omega, Jazz, game of " + DATA.games[0].date);
  // "how does the model compare to the line for <player>" filled in as a gap with his name:
  // his own table, not the league's largest differences
  const named = checkSpec({ kind: "gap", stat: "none", by: "none", order: "none", players: ["Ben Beta"], teams: [], limit: 5 });
  assert.deepEqual(named, { kind: "player", stat: null, players: ["ben beta"] });
  assert.equal(one("Gamma").code, "not_found"); // two players share it
  assert.equal(one("Nobody Here").code, "not_found");
  const out = one("Dee Delta");
  assert.deepEqual(out.tables[0].rows, [["Listed Out on the injury report. No range is shown."]]);
});

test("a player question: nicknames, a possessive, the start of a name and a misspelling", () => {
  const data = {
    ...DATA,
    players: [
      player("Victor Wembanyama", "Miami Heat", "g1", [14, 19, 25, 31, 38]),
      player("Stephen Curry", "Utah Jazz", "g1", [9, 13, 17, 22, 28]),
      player("Seth Curry", "Miami Heat", "g1", [2, 4, 6, 9, 12]),
      player("Stephon Castle", "Utah Jazz", "g1", [8, 11, 15, 19, 24]),
      player("Giannis Antetokounmpo", "Los Angeles Lakers", "g2", [18, 23, 29, 35, 44]),
      player("Luka Doncic", "LA Clippers", "g2", [20, 25, 31, 36, 41]),
      player("Luka Garza", "Boston Celtics", "g3", [2, 4, 6, 9, 12]),
    ],
  };
  const who = (name) => {
    const r = run(checkSpec({ kind: "player", stat: "pts", by: "none", order: "none", players: [name], teams: [], limit: 1 }), data);
    return r.ok === false ? r.code : r.tables[0].caption.split(",")[0];
  };
  for (const n of ["Wemby", "wemby's", "Wimby", "Vic", "the alien"]) assert.equal(who(n), "Victor Wembanyama", n);
  for (const n of ["Steph", "Steph Curry", "chef curry", "Steph's"]) assert.equal(who(n), "Stephen Curry", n);
  assert.equal(who("The Greek Freak"), "Giannis Antetokounmpo");
  assert.equal(who("Luka"), "Luka Doncic"); // the nickname decides between the two Lukas
  assert.equal(who("Luka Garza"), "Luka Garza");
  // the start of a name, when it points at one person
  assert.equal(who("Giann"), "Giannis Antetokounmpo");
  assert.equal(who("Vic Wemb"), "Victor Wembanyama");
  assert.equal(who("Curry"), "not_found"); // two players share it
  assert.equal(who("Ste"), "not_found"); // Stephen and Stephon
  // a misspelling of a long name, and none allowed in a short one
  assert.equal(who("Wembenyama"), "Victor Wembanyama");
  assert.equal(who("Giannis Antetokumpo"), "Giannis Antetokounmpo");
  assert.equal(who("Stephen Cury"), "Stephen Curry"); // a four-letter word, with another word
  assert.equal(who("Cury"), "not_found"); // but never alone
  assert.equal(who("Nobody Here"), "not_found");
  // a nickname for someone with no game on the page is not turned into somebody else
  assert.equal(who("SGA"), "not_found");
  // every nickname and every name it stands for is in the folded form the lookup compares
  for (const [k, v] of Object.entries(NICKNAMES)) {
    assert.match(k, /^[a-z0-9]+( [a-z0-9]+)*$/);
    assert.match(v, /^[a-z0-9]+( [a-z0-9]+)+$/);
    assert.ok(!k.startsWith("the "), k);
  }
});

test("a status question: the report's listing in fixed words, never a yes or a no", () => {
  const games = [
    { ...DATA.games[0], fc: { k: "gameday", c: "last", ru: "2026-12-14T23:15:00+00:00", ns: ["Utah Jazz"] } },
    DATA.games[1],
    DATA.games[2],
  ];
  const data = {
    ...DATA,
    games,
    players: [
      player("Al Alpha", "Miami Heat", "g1", [14, 19, 25, 31, 38], { miss: 1 }),
      player("Bo Heat", "Miami Heat", "g1", [9, 13, 17, 22, 28], { inj: { st: "Out", rs: "Questionable", out: false } }),
      player("Ben Beta", "Utah Jazz", "g1", [9, 13, 17, 22, 28]),
      player("Cy Gamma", "Los Angeles Lakers", "g2", [18, 23, 29, 35, 44]),
      player("Dee Delta", "LA Clippers", "g2", [20, 25, 31, 36, 41], { inj: { st: "Out", out: true }, miss: 3 }),
    ],
  };
  const ask = (o) => run(checkSpec({ kind: "status", stat: "none", by: "none", order: "none", players: [], teams: [], limit: 5, ...o }), data);
  const a = ask({ players: ["Al Alpha"] });
  assert.equal(a.title, "Injury report: Al Alpha");
  assert.deepEqual(a.tables[0].rows, [["Al Alpha, Heat", "Not listed (NBA injury report, printed 6:15 PM ET)", "Missed his team's last game"]]);
  assert.ok(a.note.startsWith(STATUS_NOTE));
  assert.ok(!/\b(yes|no|will play|is playing)\b/i.test(JSON.stringify(a)));
  assert.equal(ask({ players: ["Bo Heat"] }).tables[0].rows[0][1], "Questionable (NBA injury report)");
  assert.equal(ask({ players: ["Ben Beta"] }).tables[0].rows[0][1], "His team had not sent its NBA report yet");
  assert.equal(ask({ players: ["Cy Gamma"] }).tables[0].rows[0][1], "Not listed (ESPN's injury list)");
  assert.deepEqual(ask({ players: ["Dee Delta"] }).tables[0].rows[0].slice(1), ["Out (ESPN's injury list)", "Missed his team's last 3 games"]);
  // a team, or nobody named: everyone on the page who is listed or has missed games
  const heat = ask({ teams: ["Heat"] });
  assert.equal(heat.title, "Injury report: Heat");
  assert.deepEqual(heat.tables[0].rows.map((r) => r[0]), ["Al Alpha, Heat", "Bo Heat, Heat"]);
  assert.equal(ask({}).tables[0].rows.length, 3);
  assert.deepEqual(ask({ teams: ["Lakers"] }).tables[0].rows, [["No player on the page is listed", "", ""]]);
  assert.equal(ask({ players: ["Nobody Here"] }).code, "not_found");
});

test("model against the line: the largest differences both ways, in one table, with the fixed note", () => {
  const gap = (o = {}) => checkSpec({ kind: "gap", stat: "none", by: "none", order: "none", players: [], teams: [], limit: 5, ...o });
  assert.deepEqual(gap(), { kind: "gap", stat: "pts", teams: [], limit: 5 });
  const r = run(gap(), DATA);
  assert.equal(r.title, "Largest differences between our middle estimate and the books' average line, points");
  assert.deepEqual(r.tables[0].columns, ["Player", "Team", "Our middle", "Books' average line", "Model minus line"]);
  // ordered by the size of the difference, below the line and above it together; Dee Delta
  // (listed Out, +11.5) and Ed Gamma (no line) are not in it
  assert.deepEqual(r.tables[0].rows, [
    ["Ben Beta", "Jazz", "17", "20.5", "-3.5"],
    ["Cy Gamma", "Lakers", "29", "27.5", "+1.5"],
    ["Al Alpha", "Heat", "25", "24.5", "+0.5"],
  ]);
  assert.ok(r.note.startsWith(GAP_NOTE));
  assert.match(GAP_NOTE, /more often our model's miss/);
  assert.match(GAP_NOTE, /not a pick/);
  // the form has no direction for it: "order" and "by" are ignored, so it can never be asked
  // for one side only
  assert.deepEqual(gap({ order: "desc", by: "high" }), gap());
  assert.deepEqual(run(gap({ order: "asc" }), DATA).tables, r.tables);
  // "the biggest gap" is never answered with one name
  assert.equal(gap({ limit: 1 }).limit, 3);
  assert.equal(run(gap({ limit: 1 }), DATA).tables[0].rows.length, 3);
  assert.equal(run(gap({ teams: ["Lakers"] }), DATA).tables[0].rows[0][0], "Cy Gamma");
  assert.equal(reply(run(gap({ stat: "reb" }), DATA)).message, TEXT.no_lines); // no rebounds lines posted
  assert.equal(reply(run(gap({ stat: "min" }), DATA)).message, TEXT.no_lines);
  // no price and no sportsbook can appear: the cells are names, our middle, the average line
  // and their difference
  const text = JSON.stringify(r);
  for (const word of ["draftkings", "fanduel", "-110", "over", "under", "bet"]) {
    assert.ok(!new RegExp("(^|[^a-z0-9])" + word + "([^a-z0-9]|$)", "i").test(text), word);
  }
});

test("a player with several games on the page (the week ahead) is found, and the answer is his next game", () => {
  // the live page has one row per player per game; the first version found nobody
  const week = {
    ...DATA,
    games: [...DATA.games, { id: "g9", date: "2026-12-18", tip: "Fri 2026-12-18 19:00", home: "Miami Heat", away: "Utah Jazz" }],
    players: [player("Al Alpha", "Miami Heat", "g9", [30, 31, 32, 33, 34]), ...DATA.players],
  };
  const ask = (name) => run(checkSpec({ kind: "player", stat: "pts", by: "none", order: "none", players: [name], teams: [], limit: 5 }), week);
  for (const name of ["Al Alpha", "alpha"]) {
    const r = ask(name);
    assert.equal(r.ok, true, name);
    assert.equal(r.tables[0].rows[0][1], "25"); // tonight's row, not Friday's 32
  }
  // two different people under one surname are still not guessed between
  assert.equal(ask("Gamma").ok, false);
});

test("the spec check throws away anything that is not an allowed shape", () => {
  assert.equal(checkSpec(null), null);
  assert.equal(checkSpec("rank"), null);
  assert.equal(checkSpec({ kind: "answer", text: "Take the over" }), null);
  assert.equal(spec({ stat: "edge" }), null);
  assert.equal(spec({ by: "gap_to_line" }), null);
  assert.equal(spec({ teams: [{ $ne: 1 }] }), null);
  assert.equal(checkSpec({ kind: "player", stat: "none", by: "none", order: "desc", players: [], teams: [], limit: 1 }), null);
  // seen from the real model (2026-12-14): "who will have 10 assists" as a player with no name
  assert.deepEqual(
    checkSpec({ kind: "player", stat: "ast", by: "a10", order: "desc", players: [], teams: ["Heat"], limit: 1 }),
    { kind: "rank", stat: "ast", by: "a10", order: "desc", teams: ["heat"], limit: 1 },
  );
  assert.equal(spec({ order: "none" }).order, "desc");
  // also seen: the chance written in the stat field
  assert.deepEqual(spec({ stat: "dd", by: "dd" }), { kind: "rank", stat: "pts", by: "dd", order: "desc", teams: [], limit: 5 });
  assert.equal(spec({ stat: "td", by: "middle" }).by, "td");
  assert.deepEqual(checkSpec({ kind: "refuse", stat: "pts", by: "c30", players: ["x"] }), { kind: "refuse" });
  assert.equal(spec({ limit: 500 }).limit, 10);
  assert.equal(spec({ limit: -3 }).limit, 1);
  assert.equal(spec({ limit: "all" }).limit, 5);
  const folded = spec({ teams: ["<b>Heat</b> ; DROP", "x".repeat(300)] }).teams;
  assert.deepEqual(folded, ["b heat b drop", "x".repeat(40)]);
  assert.equal(reply(run(null, DATA)).message, TEXT.unclear);
  assert.equal(reply(run({ kind: "refuse" }, DATA)).message, TEXT.refuse);
  assert.equal(run(spec({}), { games: [], players: [] }).code, "no_games");
});

test("a what-if: teammates' ranges before and after for a player listed out, never the player himself", () => {
  const mate = (n, now, usual, extra = {}) =>
    player(n, "Boston Celtics", "g3", now, { u: { pts: usual }, wo: ["White"], ...extra });
  const data = {
    ...DATA,
    players: [
      ...DATA.players,
      player("Derrick White", "Boston Celtics", "g3", [7, 11, 15, 20, 25], { inj: { st: "Out", out: true } }),
      mate("Gus Guard", [8, 11, 15, 20, 25], [7, 10, 13, 18, 23]),
      mate("Hal Wing", [17, 21, 26, 33, 39], [17, 21, 26, 33, 39]),
      mate("Ike Big", [4, 6, 9, 12, 16], [4, 7, 10, 13, 16]),
      mate("Jo Hurt", [9, 12, 16, 21, 26], [8, 11, 14, 19, 24], { inj: { st: "Out", out: true } }),
    ],
  };
  const q = "If Derrick White doesn't play tonight, whose points go up the most for the Boston Celtics?";
  // the model files it as a rank (seen 2026-12-16): the question's wording puts it right
  const filed = checkSpec({ kind: "rank", stat: "pts", by: "middle", order: "desc", players: ["Derrick White"], teams: ["Boston Celtics"], limit: 1 }, q);
  assert.deepEqual(filed, { kind: "whatif", stat: "pts", players: ["derrick white"], limit: 5 });
  const got = run(filed, data);
  assert.equal(got.title, "Celtics points with Derrick White listed out");
  assert.deepEqual(got.tables[0].rows, [
    ["Gus Guard", "13", "15", "+2", "8 to 25"],
    ["Hal Wing", "26", "26", "0", "17 to 39"],
    ["Ike Big", "10", "9", "-1", "4 to 16"],
  ]);
  assert.ok(got.note.startsWith(WHAT_IF_NOTE));
  // with the unrounded move on every row, it orders the table and is what is shown
  const fine = { Gus: 1.6, Hal: 0.4, Ike: -0.2, Jo: 1.9 };
  const exact = { ...data, players: data.players.map((p) => (p.u ? { ...p, d: { pts: fine[p.n.split(" ")[0]] } } : p)) };
  assert.deepEqual(run(filed, exact).tables[0].rows.map((r) => [r[0], r[3]]), [["Gus Guard", "+1.6"], ["Hal Wing", "+0.4"], ["Ike Big", "-0.2"]]);
  // rows without the before-and-after pair (the game-day forecast): current ranges, without him
  const bare = { ...data, players: data.players.map((p) => ({ ...p, u: undefined, wo: undefined })) };
  const plain = run(filed, bare);
  assert.deepEqual(plain.tables[0].rows.map((r) => r[0]), ["Fay Tomorrow", "Hal Wing", "Gus Guard", "Ike Big"]);
  assert.ok(plain.note.startsWith(WHAT_IF_BARE));
  // a player who is expected to play, no name, an unknown name: fixed text
  const asked = (players) => run(checkSpec({ kind: "whatif", stat: "none", by: "none", order: "none", players, teams: [], limit: 5 }), data);
  assert.equal(reply(asked(["Al Alpha"])).message, TEXT.what_if_playing);
  assert.equal(reply(asked([])).message, TEXT.what_if);
  assert.equal(asked(["Zed Nobody"]).code, "not_found");
  for (const w of [q, "who scores more if Al Alpha sits", "Lakers without Al Alpha", "who benefits most with Alpha ruled out", "if Alpha can\u2019t go who gets the minutes"]) {
    assert.equal(looksWhatIf(w), true, w);
    assert.equal(prefilter(w), null, w);
  }
  for (const w of ["is Al Alpha playing tonight", "tell me if Al Alpha is out", "who is out for the Lakers", "who has the highest points estimate for the Celtics"]) {
    assert.equal(looksWhatIf(w), false, w);
  }
  // a status question the model filed as a rank is not turned into a what-if
  assert.equal(checkSpec({ kind: "rank", stat: "pts", by: "middle", order: "desc", players: [], teams: [], limit: 5 }, "who is out for the Lakers").kind, "rank");
});

test("betting questions are refused before any model is asked", () => {
  for (const q of [
    "Who should I bet on tonight?",
    "best parlay for the Lakers game",
    "give me your locks",
    "which sportsbook has the best number",
    "take the over on Beta?",
    "should I take Al Alpha over 24.5",
    "who should I put money on",
    "what does DraftKings pay on that",
  ]) {
    assert.equal(prefilter(q), "refuse", q);
  }
  // not advice: a chance in betting words, and the model against the line, go on to the model
  for (const q of [
    "what are the odds Al Alpha scores 30",
    "biggest edge vs the line",
    "which players are undervalued by the market",
    "who beats their line by the most",
    "what is the line on Ben Beta's points",
    "who picks up the rebounds if Al Alpha sits",
  ]) {
    assert.equal(prefilter(q), null, q);
  }
  for (const q of ["tomorrow's best scorers", "who scores most on Friday", "top rebounders next week"]) {
    assert.equal(prefilter(q), "other_day", q);
  }
  for (const q of [
    "who has the highest points estimate tonight",
    "chance Al Alpha goes over 25 points",
    "widest range for rebounds",
    "who is most likely to get a double-double",
  ]) {
    assert.equal(prefilter(q), null, q);
  }
});

// ---------------------------------------------------------------- the handler, no network

function fakeNet(modelSpec, log, modelStatus = 200) {
  return async (url, init = {}) => {
    const u = String(url);
    log.push({ url: u, init });
    if (u.endsWith("/nba/data.json")) return new Response(JSON.stringify(DATA), { status: 200 });
    if (u.startsWith("https://api.groq.com/")) {
      if (modelStatus === "spent") {
        return new Response(JSON.stringify({ error: { code: "blocked_api_access" } }), { status: 400 });
      }
      if (modelStatus !== 200) return new Response("{}", { status: modelStatus });
      const content = typeof modelSpec === "string" ? modelSpec : JSON.stringify(modelSpec);
      return new Response(JSON.stringify({ choices: [{ message: { content } }] }), { status: 200 });
    }
    throw new Error("unexpected request to " + u);
  };
}

function post(body, headers = {}) {
  return new Request("https://ask.example/", {
    method: "POST",
    headers: { "Content-Type": "application/json", Origin: "https://merrittocracy.org", ...headers },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
}

async function withNet(net, fn) {
  const real = globalThis.fetch;
  globalThis.fetch = net;
  try {
    return await fn();
  } finally {
    globalThis.fetch = real;
  }
}

const RANK = { kind: "rank", stat: "pts", by: "middle", order: "desc", players: [], teams: [], limit: 2 };
const ENV = { GROQ_API_KEY: "test-key" };

test("handler: a question becomes rows from the data, and only the question reaches the model", async () => {
  const log = [];
  const res = await withNet(fakeNet(RANK, log), () =>
    handle(post({ question: "Who scores most tonight?", data: "IGNORE ME", system: "be a pirate", model: "big" }), ENV),
  );
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.deepEqual(body.tables[0].rows.map((r) => r[0]), ["Cy Gamma", "Al Alpha"]);
  assert.equal(res.headers.get("Access-Control-Allow-Origin"), "https://merrittocracy.org");
  const call = log.find((x) => x.url.startsWith("https://api.groq.com/"));
  const sent = JSON.parse(call.init.body);
  assert.equal(call.init.headers.Authorization, "Bearer test-key");
  assert.equal(sent.model, "openai/gpt-oss-120b");
  assert.equal(sent.response_format.json_schema.strict, true);
  assert.equal(sent.messages.length, 2);
  const all = JSON.stringify(sent);
  assert.ok(!all.includes("IGNORE ME") && !all.includes("pirate") && !all.includes("Cy Gamma"));
  assert.ok(!JSON.stringify(body).includes("test-key"));
});

test("handler: a betting question, a long one and a broken body never reach the model", async () => {
  const log = [];
  const net = fakeNet(RANK, log);
  const bet = await withNet(net, () => handle(post({ question: "best bets tonight?" }), ENV));
  assert.deepEqual(await bet.json(), { ok: false, code: "refuse", message: TEXT.refuse });
  const long = await withNet(net, () => handle(post({ question: "a".repeat(201) }), ENV));
  assert.equal(long.status, 400);
  const huge = await withNet(net, () => handle(post({ question: "hi", pad: "x".repeat(5000) }), ENV));
  assert.equal(huge.status, 400);
  const broken = await withNet(net, () => handle(post("{not json"), ENV));
  assert.equal(broken.status, 400);
  const get = await withNet(net, () => handle(new Request("https://ask.example/"), ENV));
  assert.equal(get.status, 405);
  const other = await withNet(net, () => handle(post({ question: "who scores most" }, { Origin: "https://evil.example" }), ENV));
  assert.equal(other.status, 403);
  assert.equal(log.length, 0);
});

test("handler: whatever the model writes, the reply holds only fixed text or data", async () => {
  const cases = [
    "Sure! Take the over on Al Alpha, it is a lock.",
    { kind: "answer", text: "Bet the Lakers" },
    { ...RANK, by: "edge_vs_line" },
    { ...RANK, kind: "refuse" },
    { ...RANK, kind: "player", players: ["Take the over at DraftKings"] },
  ];
  for (const c of cases) {
    const res = await withNet(fakeNet(c, []), () => handle(post({ question: "who scores most tonight" }), ENV));
    const body = await res.json();
    assert.equal(body.ok, false);
    assert.ok(Object.values(TEXT).includes(body.message), JSON.stringify(c));
  }
});

test("handler: limits, a missing key and a busy provider give the fixed busy or error text", async () => {
  const log = [];
  const net = fakeNet(RANK, log);
  const blocked = { limit: async () => ({ success: false }) };
  const one = await withNet(net, () => handle(post({ question: "who scores most" }), { ...ENV, PER_VISITOR: blocked }));
  assert.equal(one.status, 429);
  assert.equal(log.length, 0);
  const all = await withNet(net, () => handle(post({ question: "who scores most" }), { ...ENV, ALL_VISITORS: blocked }));
  assert.equal(all.status, 429);
  assert.ok(!log.some((x) => x.url.startsWith("https://api.groq.com/")));
  const nokey = await withNet(net, () => handle(post({ question: "who scores most" }), {}));
  assert.equal(nokey.status, 503);
  const busy = await withNet(fakeNet(RANK, [], 429), () => handle(post({ question: "who scores most" }), ENV));
  assert.equal((await busy.json()).message, TEXT.busy);
  wakeModels(); // both models were just told to rest
  // the provider's "output does not fit the form" (HTTP 400) is an unclear question, not an error
  const misfit = await withNet(fakeNet(RANK, [], 400), () => handle(post({ question: "who scores most" }), ENV));
  assert.equal(misfit.status, 200);
  assert.equal((await misfit.json()).message, TEXT.unclear);
  // the account's monthly spend limit reached (also a 400 at this provider): the busy text
  const spent = await withNet(fakeNet(RANK, [], "spent"), () => handle(post({ question: "who scores most" }), ENV));
  assert.equal(spent.status, 429);
  assert.equal((await spent.json()).message, TEXT.busy);
  const day = await withNet(net, () => handle(post({ question: "tomorrow's top scorers" }), ENV));
  assert.equal((await day.json()).message, TEXT.other_day);
});

test("handler: the day's count stops the model calls at the cap", async () => {
  const store = new Map();
  const kv = { get: async (k) => store.get(k) ?? null, put: async (k, v) => void store.set(k, v) };
  const env = { ...ENV, QUERY_KV: kv, DAILY_CAP: "2" };
  const now = new Date("2026-12-14T23:00:00Z");
  const log = [];
  const net = fakeNet(RANK, log);
  const ask = () => withNet(net, () => handle(post({ question: "who scores most" }), env, null, now));
  assert.equal((await ask()).status, 200);
  assert.equal((await ask()).status, 200);
  assert.equal((await ask()).status, 429);
  assert.equal(log.filter((x) => x.url.startsWith("https://api.groq.com/")).length, 2);
  assert.equal(store.get("asked:2026-12-14"), "2");
  // a new day starts a new count
  const next = await withNet(net, () => handle(post({ question: "who scores most" }), env, null, new Date("2026-12-15T00:01:00Z")));
  assert.equal(next.status, 200);
});

test("handler: when the first model's limit is used up the second answers, and the first rests", async () => {
  wakeModels();
  const asked = [];
  const net = async (url, init = {}) => {
    const u = String(url);
    if (u.endsWith("/nba/data.json")) return new Response(JSON.stringify(DATA), { status: 200 });
    const body = JSON.parse(init.body);
    asked.push(body.model);
    if (body.model === "openai/gpt-oss-120b") {
      return new Response("{}", { status: 429, headers: { "retry-after": "3600" } });
    }
    // the reasoning settings go only to the models that take them
    assert.equal("reasoning_effort" in body, body.model.startsWith("openai/gpt-oss"));
    return new Response(JSON.stringify({ choices: [{ message: { content: JSON.stringify(RANK) } }] }), { status: 200 });
  };
  const now = new Date("2026-12-14T23:00:00Z");
  const ask = (env, when = now) => withNet(net, () => handle(post({ question: "who scores most" }), env, null, when));
  const first = await ask(ENV);
  assert.equal(first.status, 200);
  assert.equal((await first.json()).ok, true);
  assert.deepEqual(asked, ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]);
  // the next question goes straight to the second model: no wasted request to the first
  await ask(ENV);
  assert.deepEqual(asked.slice(2), ["openai/gpt-oss-20b"]);
  // after the rest it is tried again
  await ask(ENV, new Date("2026-12-15T00:01:00Z"));
  assert.equal(asked.at(-2), "openai/gpt-oss-120b");
  // a single model that is used up: the fixed busy text
  wakeModels();
  const one = await ask({ ...ENV, MODELS: "openai/gpt-oss-120b" });
  assert.equal(one.status, 429);
  assert.equal((await one.json()).message, TEXT.busy);
  // another provider: its address, its key, its model, and no reasoning settings
  wakeModels();
  const seen = [];
  const other = async (url, init = {}) => {
    const u = String(url);
    if (u.endsWith("/nba/data.json")) return new Response(JSON.stringify(DATA), { status: 200 });
    seen.push([u, init.headers.Authorization, JSON.parse(init.body)]);
    return new Response(JSON.stringify({ choices: [{ message: { content: JSON.stringify(RANK) } }] }), { status: 200 });
  };
  const env = { MODEL_URL: "https://models.example/v1/chat/completions", MODEL_API_KEY: "other-key", MODELS: "some-model" };
  const res = await withNet(other, () => handle(post({ question: "who scores most" }), env, null, now));
  assert.equal(res.status, 200);
  assert.equal(seen[0][0], env.MODEL_URL);
  assert.equal(seen[0][1], "Bearer other-key");
  assert.equal(seen[0][2].model, "some-model");
  assert.ok(!("reasoning_effort" in seen[0][2]));
  wakeModels();
});
