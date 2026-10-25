"""Check that a Gemini API key can reach Gemma 4 - the model HiperPulse uses.

Runs four checks against the Gemini API:
  1. the key is valid and Gemma models are listed for it
  2. plain text generation
  3. JSON output (what the session explainer needs)
  4. image + text input (what the recording coach needs)

Usage (from the repo root, with the backend venv active):
    python scripts/test_gemma.py                    # key from GEMINI_API_KEY or .env
    python scripts/test_gemma.py --image face.jpg   # use your own photo for check 4
    python scripts/test_gemma.py --model gemma-4-31b-it

The key is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_key() -> str | None:
    if os.getenv("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                return v or None
    return None


def test_png() -> bytes:
    """A small solid skin-coloured PNG, built with the standard library only."""
    w, h, rgb = 64, 48, (196, 150, 120)
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def step(name, fn):
    print(f"\n[{name}]")
    t0 = time.perf_counter()
    try:
        out = fn()
        print(f"  OK  ({time.perf_counter() - t0:.1f} s)")
        return out
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        print(f"  FAILED ({time.perf_counter() - t0:.1f} s): {msg[:400]}")
        low = msg.lower()
        if "api key not valid" in low or "api_key_invalid" in low:
            print("  -> The key is wrong. Create one at https://aistudio.google.com/apikey")
        elif "429" in low or "resource_exhausted" in low or "quota" in low:
            print("  -> Rate limit / quota reached. Wait a minute or check limits in AI Studio.")
        elif "not found" in low or "404" in low:
            print("  -> Model id not available for this key. See the model list printed above.")
        elif "permission" in low or "403" in low:
            print("  -> The key's project lacks access. Check the project in AI Studio.")
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.getenv("GEMMA_MODEL", "gemma-4-26b-a4b-it"))
    ap.add_argument("--image", help="JPEG/PNG to send in the image check")
    args = ap.parse_args()

    key = load_key()
    if not key:
        print("No key found. Set GEMINI_API_KEY in the environment or in .env at the repo root.")
        return 2
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        print("google-genai is not installed: pip install -r backend/requirements.txt")
        return 2

    # 60 s network timeout so a dropped connection fails fast instead of hanging.
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))
    print(f"Model under test: {args.model}   (key ...{key[-4:]})")
    results = {}

    def list_models():
        names = [m.name.removeprefix("models/") for m in client.models.list()]
        gemma = sorted(n for n in names if "gemma" in n)
        print("  Gemma models available to this key:", ", ".join(gemma) or "none")
        if args.model not in gemma:
            print(f"  WARNING: {args.model} is not in the list above.")
        return gemma

    results["models"] = step("1. key + model list", list_models)
    if results["models"] is None:
        print("\nRESULT: the key could not list models - fix it before running the other checks.")
        return 1

    def text():
        r = client.models.generate_content(
            model=args.model, contents="Reply with exactly: Gemma is working.")
        print("  reply:", (r.text or "").strip()[:200])
        return r.text

    results["text"] = step("2. text generation", text)

    def json_mode():
        schema = {"type": "object", "properties": {"headline": {"type": "string"},
                                                   "tips": {"type": "array", "items": {"type": "string"}}},
                  "required": ["headline", "tips"]}
        # Same request shape the app uses: system instruction + JSON mime type, schema in the prompt.
        cfg = types.GenerateContentConfig(
            system_instruction="You explain an experimental camera pulse estimate. No medical advice.",
            response_mime_type="application/json", temperature=0.3)
        r = client.models.generate_content(
            model=args.model, config=cfg,
            contents="Estimate 72 bpm, quality fair. Give a headline and two recording tips. "
                     "Reply with one JSON object matching this schema: " + json.dumps(schema))
        text = (r.text or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        data = json.loads(text)
        print("  parsed JSON:", json.dumps(data)[:300])
        return data

    results["json"] = step("3. JSON output (system instruction + JSON mode)", json_mode)

    def image():
        if args.image:
            data = Path(args.image).read_bytes()
            mime = "image/png" if args.image.lower().endswith(".png") else "image/jpeg"
        else:
            data, mime = test_png(), "image/png"
        r = client.models.generate_content(
            model=args.model,
            contents=[types.Part.from_bytes(data=data, mime_type=mime),
                      "Describe the lighting and main colour of this image in one sentence."])
        print("  reply:", (r.text or "").strip()[:300])
        return r.text

    results["image"] = step("4. image + text (recording coach)", image)

    ok = all(results[k] for k in ("models", "text", "image"))
    print("\nSummary:", {k: ("ok" if v else "failed") for k, v in results.items()})
    if ok and not results["json"]:
        print("JSON mode failed this time. The app retries with a plain prompt; run the test again.")
    print("RESULT:", "Gemma 4 is ready for HiperPulse." if ok and results["json"]
          else "Mostly working - see above." if ok else "Fix the failed checks above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
