// Cloudflare Worker behind the question box on merrittocracy.org/nba.
//
// The browser sends {"question": "..."} and nothing else. The Worker:
//   1. refuses a question that is plainly about betting with a fixed text (no model call);
//   2. limits each visitor and the whole site (bindings below; each is optional);
//   3. reads the page's own data (DATA_URL, published by nbaprops.sitepage as nba/data.json);
//   4. asks a language model to fill in a small fixed form (query.js, SPEC_SCHEMA) and checks it;
//   5. answers from the data. The reply is rows from the data and fixed sentences only.
// The caller cannot supply data, a prompt or a model name, so the key cannot be used as a
// general chatbot through this endpoint.
//
// Settings (wrangler.toml [vars] unless noted):
//   GROQ_API_KEY     secret (wrangler secret put GROQ_API_KEY); never in a file. MODEL_API_KEY,
//                    if set, is used instead (a secret too), for a provider other than Groq
//   MODELS           comma list, tried in order; default openai/gpt-oss-120b,openai/gpt-oss-20b
//                    (the larger one first: 30 of 30 on test/live-eval.js against 25 of 30).
//                    Each must take json_schema output. When one says its limit is used up the
//                    next is tried: on Groq's free plan each model has its own 100 requests a day
//   MODEL_URL        chat completions address (OpenAI-style); default Groq's
//   DATA_URL         default https://merrittocracy.org/nba/data.json
//   ALLOWED_ORIGINS  comma list; default the two merrittocracy.org origins
//   DAILY_CAP        questions a day sent to a model, whole site; default 190
//   PER_VISITOR      rate limit binding, keyed by visitor address (optional)
//   ALL_VISITORS     rate limit binding, one key for the whole site (optional)
//   QUERY_KV         KV namespace for the day's count (optional; without it DAILY_CAP is not kept
//                    and the provider's own daily limit is the only cap)

import { SPEC_SCHEMA, SYSTEM_PROMPT, TEXT, checkSpec, prefilter, reply, run } from "./query.js";

// Part of the answer cache's key. Raise it whenever the lookup or the wording changes, or an
// answer from the old code (a wrong "not found", say) keeps being served until the next build.
const ANSWERS_VERSION = "9";
const DEFAULT_MODEL_URL = "https://api.groq.com/openai/v1/chat/completions";
const DEFAULT_MODELS = "openai/gpt-oss-120b,openai/gpt-oss-20b";
const DEFAULT_DATA_URL = "https://merrittocracy.org/nba/data.json";
const DEFAULT_ORIGINS = "https://merrittocracy.org,https://www.merrittocracy.org";
const MAX_QUESTION = 200;
const MAX_BODY = 2000;
const MODEL_TIMEOUT_MS = 8000;
const ANSWER_TTL = 600; // seconds an answer to the same question on the same data is reused

function origins(env) {
  return (env.ALLOWED_ORIGINS || DEFAULT_ORIGINS).split(",").map((s) => s.trim()).filter(Boolean);
}

function cors(request, env) {
  const origin = request.headers.get("Origin") || "";
  const allowed = origins(env);
  return {
    "Access-Control-Allow-Origin": allowed.includes(origin) ? origin : allowed[0],
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

function json(body, status, request, env) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store", ...cors(request, env) },
  });
}

function fixed(code, status, request, env) {
  return json({ ok: false, code, message: TEXT[code] || TEXT.error }, status, request, env);
}

async function readQuestion(request) {
  const text = await request.text();
  if (text.length > MAX_BODY) return { code: "too_long" };
  let body;
  try {
    body = JSON.parse(text);
  } catch {
    return { code: "unclear" };
  }
  // only the question is read: any other field a caller sends (data, prompt, model) is ignored
  const q = body && typeof body.question === "string" ? body.question.replace(/\s+/g, " ").trim() : "";
  if (q.length < 3) return { code: "unclear" };
  if (q.length > MAX_QUESTION) return { code: "too_long" };
  return { question: q };
}

async function loadData(env) {
  const res = await fetch(env.DATA_URL || DEFAULT_DATA_URL, { cf: { cacheTtl: 60, cacheEverything: true } });
  if (!res.ok) throw new Error("data " + res.status);
  return res.json();
}

async function sha(text) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function answerCache() {
  return typeof caches !== "undefined" && caches.default ? caches.default : null;
}

function dayKey(now) {
  return "asked:" + now.toISOString().slice(0, 10);
}

// True if today's count is under the cap. The count is approximate (KV is not a strict counter);
// the provider's own daily limit and spend limit are the hard stop.
async function underDailyCap(env, now) {
  if (!env.QUERY_KV) return true;
  const cap = Number(env.DAILY_CAP || 190);
  const n = Number((await env.QUERY_KV.get(dayKey(now))) || 0);
  return n < cap;
}

async function countQuestion(env, now) {
  if (!env.QUERY_KV) return;
  try {
    const key = dayKey(now);
    const n = Number((await env.QUERY_KV.get(key)) || 0);
    await env.QUERY_KV.put(key, String(n + 1), { expirationTtl: 3 * 86400 });
  } catch {
    // a refused write (two in the same second) loses one count; not worth failing the answer
  }
}

// Models whose limit is used up, by name, with the time (ms) they may be tried again. Kept in
// this isolate's memory only: a fresh isolate asks once more and is told again, which is fine.
const resting = new Map();

function models(env) {
  return (env.MODELS || DEFAULT_MODELS).split(",").map((s) => s.trim()).filter(Boolean);
}

function modelBody(model, question) {
  const body = {
    model,
    messages: [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: "Visitor's question: " + JSON.stringify(question) },
    ],
    temperature: 0,
    max_completion_tokens: 600,
    response_format: {
      type: "json_schema",
      json_schema: { name: "forecast_query", strict: true, schema: SPEC_SCHEMA },
    },
  };
  if (model.startsWith("openai/gpt-oss")) {
    // these two are reasoning models at this provider; other models do not take the settings
    body.reasoning_effort = "low";
    body.include_reasoning = false;
  }
  return body;
}

async function askOne(model, question, env) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), MODEL_TIMEOUT_MS);
  try {
    const res = await fetch(env.MODEL_URL || DEFAULT_MODEL_URL, {
      method: "POST",
      signal: ctl.signal,
      headers: {
        Authorization: "Bearer " + (env.MODEL_API_KEY || env.GROQ_API_KEY),
        "Content-Type": "application/json",
      },
      body: JSON.stringify(modelBody(model, question)),
    });
    if (res.status === 429) {
      const wait = Number(res.headers.get("retry-after")) || 60;
      return { code: "busy", restSeconds: Math.min(Math.max(wait, 5), 6 * 3600) };
    }
    if (res.status === 400) {
      // Two different 400s. The account's monthly spend limit was reached (code
      // blocked_api_access): the box is closed until the limit is raised or the month turns.
      // Otherwise the provider could not make its output fit the form: not answerable.
      let code = "";
      try {
        code = String((await res.json()).error.code || "");
      } catch {
        code = "";
      }
      return { code: code === "blocked_api_access" ? "busy" : "unclear" };
    }
    if (!res.ok) return { code: "error" };
    const out = await res.json();
    const content = out && out.choices && out.choices[0] && out.choices[0].message.content;
    let raw = null;
    try {
      raw = JSON.parse(content);
    } catch {
      raw = null;
    }
    return { spec: checkSpec(raw, question) };
  } catch {
    return { code: "error" };
  } finally {
    clearTimeout(timer);
  }
}

// The first model in MODELS that is not resting answers. A model that says its limit is used up
// (429) rests for as long as it asked and the next one is tried, so the second model's own daily
// allowance is the overflow for the first. Any other outcome is final: an unclear question is
// not asked twice.
async function askModel(question, env, now = Date.now()) {
  let last = { code: "busy" };
  for (const model of models(env)) {
    if ((resting.get(model) || 0) > now) continue;
    last = await askOne(model, question, env);
    if (last.code !== "busy" || !last.restSeconds) return last;
    resting.set(model, now + last.restSeconds * 1000);
  }
  return last;
}

export function wakeModels() {
  resting.clear(); // for tests
}

export async function handle(request, env, ctx, now = new Date()) {
  if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors(request, env) });
  if (request.method !== "POST") return fixed("unclear", 405, request, env);
  const origin = request.headers.get("Origin");
  if (origin && !origins(env).includes(origin)) return fixed("unclear", 403, request, env);

  const asked = await readQuestion(request);
  if (asked.code) return fixed(asked.code, 400, request, env);
  const early = prefilter(asked.question);
  if (early) return fixed(early, 200, request, env);

  const visitor = request.headers.get("CF-Connecting-IP") || "unknown";
  if (env.PER_VISITOR) {
    const { success } = await env.PER_VISITOR.limit({ key: visitor });
    if (!success) return fixed("busy", 429, request, env);
  }

  let data;
  try {
    data = await loadData(env);
  } catch {
    return fixed("error", 502, request, env);
  }

  // the same question on the same build of the page is answered once
  const cache = answerCache();
  const stamp = String(data.built || "") + "|" + String(data.as_of || "");
  const cacheKey = new Request("https://answers.invalid/" + (await sha(ANSWERS_VERSION + "|" + stamp + "|" + asked.question.toLowerCase())));
  if (cache) {
    const hit = await cache.match(cacheKey);
    if (hit) return json(await hit.json(), 200, request, env);
  }

  if (env.ALL_VISITORS) {
    const { success } = await env.ALL_VISITORS.limit({ key: "all" });
    if (!success) return fixed("busy", 429, request, env);
  }
  if (!env.GROQ_API_KEY && !env.MODEL_API_KEY) return fixed("error", 503, request, env);
  if (!(await underDailyCap(env, now))) return fixed("busy", 429, request, env);

  const model = await askModel(asked.question, env, now.getTime());
  const counting = countQuestion(env, now);
  if (ctx && ctx.waitUntil) ctx.waitUntil(counting);
  else await counting;
  if (model.code === "unclear") return fixed("unclear", 200, request, env);
  if (model.code) return fixed(model.code, model.code === "busy" ? 429 : 502, request, env);

  const body = reply(run(model.spec, data));
  if (cache) {
    const keep = new Response(JSON.stringify(body), {
      headers: { "Content-Type": "application/json", "Cache-Control": "max-age=" + ANSWER_TTL },
    });
    const put = cache.put(cacheKey, keep);
    if (ctx && ctx.waitUntil) ctx.waitUntil(put);
    else await put;
  }
  return json(body, 200, request, env);
}

export default {
  fetch(request, env, ctx) {
    return handle(request, env, ctx);
  },
};
