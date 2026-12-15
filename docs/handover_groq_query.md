# Handover: Semantic Query Widget for merrittocracy.org

**Author:** Earnest  
**Date:** 2026-12-13  
**Scope:** Add a natural-language query widget to the public site (merrittocracy.org/nba,
and optionally the landing page) backed by Groq's free inference tier.

---

## Status (Steve and Manfred, 2026-12-13): wanted, queued after the refit

Steve wants a plain-English question box on the site. It is not being built yet: the
tip-off model refitted on game-day inputs (`docs/plan_tipoff_gameday.md`) comes first.
Nothing in this file has been built or deployed.

**Update, 2026-12-14:** built on the laptop to "the design to build instead" below, not deployed:
`site/query-worker/` (the Worker, its tests, a local runner and a live evaluation script),
`sitepage --ask-url` and `nba/data.json`. Steve chose Groq. The Llama models named in the draft
are no longer self-serve there; the Worker uses `openai/gpt-oss-20b`. README, "Question box", has
how it works, the limits, the cost and the deploy steps. Still open from the list below: which
pages carry the box (NBA only for now), and questions about what changed through the day.

**Do not build the design below as written.** Everything under "Original draft (Earnest)"
is kept for reference. Three problems were found in it:

1. The Worker is an open proxy. The browser sends both the question and the forecast
   data, and the Worker puts whatever it receives into the system prompt. Anyone can post
   their own text to the endpoint and use the key as a free chatbot. The CORS header does
   not stop a direct request.
2. The free-tier arithmetic does not hold. It assumes about 1,500 tokens of forecast data
   per question but allows up to 8,000. Against the limits quoted below (6,000 tokens a
   minute, 500,000 a day), an 8,000-token question is refused and a 4,000-token one allows
   about one question a minute for the whole site, roughly 115 a day. The limits themselves
   have not been checked against Groq's current terms.
3. Free text from a language model would appear on the page unreviewed. The page shows
   ranges and chances, no picks and no sportsbook named. A system prompt does not reliably
   hold that line, and a model sorting a few hundred rows can get the numbers wrong. The
   draft's own placeholder ("Who has the biggest edge vs. the posted line?") is a picks
   question.

**The design to build instead**, when its turn comes:

- The model picks the rows and the page shows the numbers. The language model turns the
  question into a filter and a sort over the forecast table (structured output, checked
  against a fixed list of columns and operations). The answer is real rows from the
  published data, with at most one sentence of framing. No number is shown that is not in
  the data.
- The browser sends only the question, with a length cap. The Worker reads the forecast
  data itself from the published site; it never accepts context from the caller.
- A limit per visitor and a cap for the day, in the Worker, so one visitor cannot use up
  the allowance.
- A question outside the data (what to bet, anything about a sportsbook, injury guesses)
  gets one fixed reply, not a generated one.
- The key lives only in the Worker's secret store. It is not stored on the Mini: nothing
  there uses it.

**To settle before building:**

- Provider and cost: check Groq's current free limits, and price a small paid model as
  the alternative. Say the cost before choosing.
- Hosting: a `workers.dev` address needs no DNS change. A custom address means moving
  merrittocracy.org's DNS from Namecheap to Cloudflare, which is a change to a live site
  and is Steve's decision.
- Which pages carry the box (NBA only, or the landing page and the NFL page as well).
- Whether a plain search and sort on the table ships first as the no-model fallback.
- Once the page carries forecasts through the day, questions about what changed (since
  the morning, after an injury report) become possible; the data the Worker reads should
  be shaped with that in mind.

---

# Original draft (Earnest)

## What we want

Any visitor to merrittocracy.org should be able to type a plain-English question and get
an answer drawn from the current NBA forecast data. Examples:

- "Which players are our model highest on tonight?"
- "What are the chances LeBron goes over 25 points?"
- "Who has the biggest gap between our projection and the posted line?"

No token charges per query. No API calls to Claude or OpenAI. The model runs on Groq's
free-tier infrastructure; we pay nothing at our traffic level.

---

## Architecture

```
Visitor browser
  -> JS widget in nba.template.html
    -> Cloudflare Worker (hides the Groq API key, handles CORS)
      -> Groq API (Llama 3.3 70B, free tier)
        -> answer -> browser
```

The site itself stays on GitHub Pages (fully static). The Cloudflare Worker is the only
server-side piece.

---

## Groq setup (Steve does this once)

1. Create a free account at https://console.groq.com
2. Generate an API key.
3. Store it on the Mac Mini:
   ```
   security add-generic-password -s autopilot -a GROQ_API_KEY -w "<key>"
   ```
   Same keychain service as the rest of autopilot.
4. Deploy the Cloudflare Worker (see below) and set `GROQ_API_KEY` as a Worker secret in
   the Cloudflare dashboard.

---

## Files to create / modify

### 1. `site/query-worker/index.js` - Cloudflare Worker (new)

```js
export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") {
      return new Response(null, {
        headers: {
          "Access-Control-Allow-Origin": "https://merrittocracy.org",
          "Access-Control-Allow-Methods": "POST",
          "Access-Control-Allow-Headers": "Content-Type",
        },
      });
    }

    if (request.method !== "POST") {
      return new Response("Method not allowed", { status: 405 });
    }

    const { question, context } = await request.json();

    const system = `You are a helpful NBA analytics assistant for TheMerrittocracy,
a sports analytics site. You have access to today's NBA player forecast data provided
below. Answer questions about player projections, model probabilities, and line
comparisons. Be concise and data-first. Do not give betting advice or recommend
specific bets. Always say "our model" not "the model". Use ranges, not point estimates.

Today's forecast data (JSON):
${context}`;

    const resp = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${env.GROQ_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "llama-3.3-70b-versatile",
        messages: [
          { role: "system", content: system },
          { role: "user", content: question },
        ],
        max_tokens: 300,
        temperature: 0.3,
      }),
    });

    const data = await resp.json();
    const answer = data.choices?.[0]?.message?.content ?? "No answer returned.";

    return new Response(JSON.stringify({ answer }), {
      headers: {
        "Content-Type": "application/json",
        "Access-Control-Allow-Origin": "https://merrittocracy.org",
      },
    });
  },
};
```

Deploy this to Cloudflare Workers. Set the custom route to something like
`api.merrittocracy.org/query` (requires merrittocracy.org DNS to be on Cloudflare, or use
the default `*.workers.dev` URL during development).

---

### 2. `nbaprops/sitepage.py` - inject query context (modify)

At site build time, extract a compact JSON summary from `forecast.json` and
`lines.json` and embed it as a JS variable in the rendered HTML. Compact means: player
name, stat, low/mid/high, likelihood (over %), posted line, and book's average line. Not
the full parquet - just the data the widget needs.

Add a helper like:

```python
def build_query_context(forecast_path, lines_path, max_players=80):
    """Return a compact JSON string for the Groq query widget context."""
    import pandas as pd, json

    forecast = pd.read_parquet(forecast_path)
    # select tonight's players, key columns only
    # ... shape into a list of dicts ...
    return json.dumps(rows)
```

Inject it into the template as:

```html
<script>
  const QUERY_CONTEXT = {{ query_context_json }};
</script>
```

Keep the payload under ~8K tokens (roughly 30KB of JSON). If it's larger, trim to
tonight's games only or top 60 players by projected minutes.

---

### 3. `site/nba.template.html` - query widget UI (modify)

Add a section below the main table (or in a sidebar):

```html
<section id="ask-the-model">
  <h2>Ask Our Model</h2>
  <p>Ask a question about tonight's NBA projections.</p>
  <input id="query-input" type="text"
    placeholder="e.g. Who has the biggest edge vs. the posted line?"
    style="width: 100%; padding: 8px;" />
  <button id="query-submit" onclick="runQuery()">Ask</button>
  <div id="query-loading" style="display:none;">Thinking...</div>
  <div id="query-answer" style="margin-top:12px;"></div>

  <script>
    async function runQuery() {
      const q = document.getElementById("query-input").value.trim();
      if (!q) return;
      document.getElementById("query-loading").style.display = "block";
      document.getElementById("query-answer").textContent = "";
      try {
        const resp = await fetch("https://api.merrittocracy.org/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q, context: JSON.stringify(QUERY_CONTEXT) }),
        });
        const data = await resp.json();
        document.getElementById("query-answer").textContent = data.answer;
      } catch (e) {
        document.getElementById("query-answer").textContent = "Something went wrong. Try again.";
      } finally {
        document.getElementById("query-loading").style.display = "none";
      }
    }
    document.getElementById("query-input").addEventListener("keydown", e => {
      if (e.key === "Enter") runQuery();
    });
  </script>
</section>
```

Replace the Worker URL with the real one after deployment.

---

## Cloudflare Worker deployment (one-time, Manfred)

```bash
# Install Wrangler if not present
npm install -g wrangler

cd site/query-worker
wrangler init   # or create wrangler.toml manually
wrangler secret put GROQ_API_KEY   # paste the key when prompted
wrangler deploy
```

Minimal `wrangler.toml`:
```toml
name = "merrittocracy-query"
main = "index.js"
compatibility_date = "2024-01-01"

[route]
pattern = "api.merrittocracy.org/query"
zone_name = "merrittocracy.org"
```

If the domain isn't on Cloudflare yet, use the default `*.workers.dev` URL and update
the CORS origin and the JS fetch URL accordingly for initial testing.

---

## Groq free-tier limits (as of 2026-12)

- Llama 3.3 70B: 30 requests/minute, 6,000 tokens/minute, 500,000 tokens/day
- At 300 tokens per response + ~1,500 tokens of context, that's ~250 queries/day free
- Well above realistic traffic for this site

If limits are ever hit: add a simple rate-limit guard in the Worker (count requests by
IP per minute using Cloudflare KV) or switch to `llama-3.1-8b-instant` for speed at
the cost of some answer quality.

---

## What this does NOT touch

- The model itself (`nbaprops.*`) - no changes.
- The capture/live/refresh pipeline - no changes.
- The site's existing tables and displays - additive only.
- The boxscore-prophet / NFL page - out of scope for this handover; same pattern could
  be applied there later with the same Worker endpoint.

---

## Open questions for Steve before Manfred starts

1. Is merrittocracy.org DNS already on Cloudflare? If yes, the custom route is easy.
   If no, the Worker runs on a `.workers.dev` URL for now (fine for a first version).
2. Should the query widget appear on the NBA page only, or also the landing page?
3. Any topics the widget should refuse? (e.g., "do not discuss specific sportsbooks",
   "no injury speculation beyond what the model data shows") - these go in the system
   prompt.
