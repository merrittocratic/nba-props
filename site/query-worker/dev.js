// Local run of the question box, for trying it with a real key before anything is deployed.
//
//   uv run python -m nbaprops.sitepage --build-dir DIR --ask-url http://localhost:8787/ask ...
//   GROQ_API_KEY=... node site/query-worker/dev.js DIR/public        # key from the environment
//   open http://localhost:8787/nba/
//
// It serves the built pages from the folder given and answers POST /ask with the same handler
// the Worker runs (src/index.js), reading that folder's nba/data.json. No rate limits here.
// Without GROQ_API_KEY the betting refusal still works and every other question gets the fixed
// error text. The key is read from the environment only and never printed.

import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { join, normalize } from "node:path";

import { handle } from "./src/index.js";

const root = process.argv[2];
const port = Number(process.env.PORT || 8787);
if (!root) {
  console.error("usage: node dev.js <public folder>");
  process.exit(2);
}
const origin = "http://localhost:" + port;
const env = {
  GROQ_API_KEY: process.env.GROQ_API_KEY,
  MODELS: process.env.MODELS,
  MODEL_URL: process.env.MODEL_URL,
  DATA_URL: origin + "/nba/data.json",
  ALLOWED_ORIGINS: origin,
};
const TYPES = { html: "text/html; charset=utf-8", json: "application/json" };

createServer(async (req, res) => {
  try {
    if (req.url === "/ask") {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const request = new Request(origin + "/ask", {
        method: req.method,
        headers: { "Content-Type": "application/json", Origin: req.headers.origin || origin },
        body: req.method === "POST" ? Buffer.concat(chunks) : undefined,
      });
      const out = await handle(request, env, null);
      res.writeHead(out.status, Object.fromEntries(out.headers));
      res.end(await out.text());
      return;
    }
    let path = normalize(decodeURIComponent(req.url.split("?")[0])).replace(/^(\.\.[/\\])+/, "");
    if (path.endsWith("/")) path += "index.html";
    const body = await readFile(join(root, path));
    res.writeHead(200, { "Content-Type": TYPES[path.split(".").pop()] || "application/octet-stream" });
    res.end(body);
  } catch {
    res.writeHead(404);
    res.end("not found");
  }
}).listen(port, "127.0.0.1", () => {
  console.log("question box dev server on " + origin + "/nba/ (key " + (env.GROQ_API_KEY ? "set" : "not set") + ")");
});
