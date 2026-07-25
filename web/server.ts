/**
 * YOLO12 Plates - Demo web server (Bun + TypeScript)
 *
 * Endpoints:
 *   GET  /                  -> index.html
 *   GET  /static/*          -> public/ assets
 *   POST /api/detect        -> recibe imagen (multipart o base64), corre el modelo, devuelve JSON
 *   GET  /annotated/:name   -> imagenes anotadas generadas por el detector
 *   GET  /api/health        -> estado del server
 *
 * Lanza el server con:
 *   cd web
 *   bun run dev
 */

import { spawn } from "bun";
import { existsSync, mkdirSync, unlinkSync } from "node:fs";
import { join, extname, resolve } from "node:path";
import { randomUUID } from "node:crypto";

const PORT = Number(process.env.PORT ?? 8584);
const ROOT = resolve(import.meta.dir, "..");
const WEB_DIR = import.meta.dir;
const PUBLIC_DIR = join(WEB_DIR, "public");
const UPLOADS_DIR = join(WEB_DIR, "uploads");
const ANNOTATED_DIR = join(WEB_DIR, "annotated");
const PY_SCRIPT = join(WEB_DIR, "py", "detect.py");

// Path al venv Python del proyecto (heredado del setup anterior)
const PYTHON = join(ROOT, ".venv-amd", "Scripts", "python.exe");
const DEFAULT_MODEL = join(ROOT, "weights", "plates_v1", "best_e04_mAP50_0.864.onnx");

for (const d of [UPLOADS_DIR, ANNOTATED_DIR]) {
  if (!existsSync(d)) mkdirSync(d, { recursive: true });
}

const SUPPORTED_MIME = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/webp",
  "image/bmp",
]);

const MAX_UPLOAD_BYTES = 20 * 1024 * 1024; // 20 MB

// ---------- helpers ----------

function jsonError(msg: string, status = 400): Response {
  return new Response(JSON.stringify({ error: msg }), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

async function runPython(imagePath: string, outAnnotated: string, opts: {
  conf: number;
  pattern: string;
  autoConf: boolean;
  ocrEngine: string;
  preprocess: boolean;
}): Promise<any> {
  const args = [
    PY_SCRIPT,
    imagePath,
    "--model",
    DEFAULT_MODEL,
    "--pattern",
    opts.pattern,
    "--ocr-engine",
    opts.ocrEngine,
    "--save-annotated",
    outAnnotated,
  ];
  if (opts.autoConf) {
    args.push("--auto-conf");
  } else {
    args.push("--conf", String(opts.conf));
  }
  if (!opts.preprocess) {
    args.push("--no-preprocess");
  }

  const proc = spawn({
    cmd: [PYTHON, ...args],
    cwd: ROOT,
    stdout: "pipe",
    stderr: "pipe",
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
  });

  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);

  if (exitCode !== 0) {
    throw new Error(`python exited with code ${exitCode}\nstderr: ${stderr}`);
  }
  try {
    return JSON.parse(stdout);
  } catch (e) {
    throw new Error(`JSON parse error: ${(e as Error).message}\nstdout: ${stdout.slice(0, 500)}`);
  }
}

function mimeToExt(mime: string): string {
  switch (mime) {
    case "image/jpeg":
    case "image/jpg":
      return ".jpg";
    case "image/png":
      return ".png";
    case "image/webp":
      return ".webp";
    case "image/bmp":
      return ".bmp";
    default:
      return ".bin";
  }
}

// ---------- API ----------

async function handleDetect(req: Request): Promise<Response> {
  const contentType = req.headers.get("content-type") ?? "";

  let imagePath: string;
  let cleanup: (() => void) | null = null;

  try {
    if (contentType.startsWith("multipart/form-data")) {
      const form = await req.formData();
      const file = form.get("image");
      if (!(file instanceof File)) return jsonError("Falta campo 'image' (File)");
      if (!SUPPORTED_MIME.has(file.type)) {
        return jsonError(`Tipo no soportado: ${file.type}`);
      }
      if (file.size > MAX_UPLOAD_BYTES) {
        return jsonError(`Imagen demasiado grande (max ${MAX_UPLOAD_BYTES / 1024 / 1024} MB)`);
      }
      const ext = mimeToExt(file.type) || extname(file.name) || ".jpg";
      const filename = `${randomUUID()}${ext}`;
      imagePath = join(UPLOADS_DIR, filename);
      await Bun.write(imagePath, file);
      cleanup = () => {
        try {
          unlinkSync(imagePath);
        } catch {}
      };
    } else if (contentType === "application/json") {
      const body = await req.json();
      if (typeof body.image_base64 !== "string") {
        return jsonError("Falta 'image_base64' (string base64)");
      }
      const b64 = body.image_base64.replace(/^data:image\/\w+;base64,/, "");
      const bytes = Buffer.from(b64, "base64");
      if (bytes.byteLength > MAX_UPLOAD_BYTES) {
        return jsonError(`Imagen demasiado grande`);
      }
      const filename = `${randomUUID()}.jpg`;
      imagePath = join(UPLOADS_DIR, filename);
      await Bun.write(imagePath, bytes);
      cleanup = () => {
        try {
          unlinkSync(imagePath);
        } catch {}
      };
    } else {
      return jsonError(
        `Content-Type no soportado. Usa multipart/form-data o application/json.`,
        415
      );
    }

    // Guardar imagen original para devolver URL
    const originalName = imagePath.split(/[\\/]/).pop()!;
    const annotatedName = `annot_${originalName}`;
    const annotatedPath = join(ANNOTATED_DIR, annotatedName);

    // Parsear query params: ?conf=X&pattern=Y&auto=1&ocr=easyocr&preprocess=1
    const url = new URL(req.url);
    const conf = Number(url.searchParams.get("conf") ?? "0.15");
    const pattern = url.searchParams.get("pattern") ?? "chile";
    const autoConf = url.searchParams.get("auto") === "1" || url.searchParams.get("auto") === "true";
    const ocrEngine = url.searchParams.get("ocr") ?? "ensemble";
    const preprocess = !(url.searchParams.get("preprocess") === "0" || url.searchParams.get("preprocess") === "false");

    const t0 = performance.now();
    const result = await runPython(imagePath, annotatedPath, {
      conf, pattern, autoConf, ocrEngine, preprocess,
    });
    const totalMs = performance.now() - t0;

    return new Response(
      JSON.stringify({
        ...result,
        server_total_ms: Math.round(totalMs),
        original_url: `/uploads/${originalName}`,
        annotated_url: `/annotated/${annotatedName}`,
      }),
      {
        status: 200,
        headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
      }
    );
  } catch (e) {
    return jsonError(`Error: ${(e as Error).message}`, 500);
  } finally {
    cleanup?.();
  }
}

// ---------- Static serving ----------

async function serveStatic(pathname: string): Promise<Response | null> {
  // Whitelist de paths
  const safe = pathname.replace(/\.\.+/g, "").replace(/^\/+/, "");
  const candidates = [
    join(PUBLIC_DIR, safe),
    join(WEB_DIR, safe), // /uploads/, /annotated/
  ];
  for (const p of candidates) {
    if (!existsSync(p)) continue;
    const file = Bun.file(p);
    return new Response(file);
  }
  return null;
}

async function handleIndex(): Promise<Response> {
  const f = Bun.file(join(PUBLIC_DIR, "index.html"));
  return new Response(f, { headers: { "Content-Type": "text/html; charset=utf-8" } });
}

// ---------- Server ----------

const server = Bun.serve({
  port: PORT,
  hostname: "0.0.0.0",
  development: process.env.NODE_ENV !== "production",

  async fetch(req: Request): Promise<Response> {
    const url = new URL(req.url);
    const { pathname } = url;
    const method = req.method;

    // CORS dev
    if (method === "OPTIONS") {
      return new Response(null, {
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type",
        },
      });
    }

    // API
    if (pathname === "/api/health" && method === "GET") {
      return new Response(
        JSON.stringify({
          ok: true,
          server: "yolo12-plates-web",
          bun: Bun.version,
          python: PYTHON,
          model: DEFAULT_MODEL,
          model_exists: existsSync(DEFAULT_MODEL),
        }),
        { headers: { "Content-Type": "application/json" } }
      );
    }
    if (pathname === "/api/detect" && method === "POST") {
      return handleDetect(req);
    }

    // Static
    if (method === "GET") {
      if (pathname === "/" || pathname === "/index.html") return handleIndex();
      const r = await serveStatic(pathname);
      if (r) return r;
    }

    return new Response("Not Found", { status: 404 });
  },
});

console.log(`\n  YOLO12 Plates - Demo Web`);
console.log(`  Server:   http://localhost:${server.port}`);
console.log(`  Bun:      v${Bun.version}`);
console.log(`  Python:   ${PYTHON}`);
console.log(`  Model:    ${DEFAULT_MODEL}`);
console.log(`  ${existsSync(DEFAULT_MODEL) ? "OK" : "MISSING"} model file`);
console.log(`\n  Endpoints:`);
console.log(`    GET  /              -> UI`);
console.log(`    GET  /api/health    -> JSON status`);
console.log(`    POST /api/detect    -> multipart/form-data 'image' field, returns JSON\n`);
