#!/usr/bin/env python3
"""Generate a short clip on the P100 with Wan 2.2 TI2V-5B Turbo.

    python3 wan_clip.py --prompt "a red fire hydrant leaking at dusk" --out /tmp/clip.webm
    python3 wan_clip.py --prompt "..." --steps 8 --width 768 --height 512 --frames 49

Prints one JSON line: {"seconds": ..., "frames": ..., "res": ..., "out": ..., "bytes": ...}

Measured on this box: 4 steps / 33 frames / 640x448 = 176 s warm, 14.3 GB peak VRAM.
Cost is ~94 s fixed (text encode + 33-frame VAE decode) + ~20.5 s per step, so raise `steps`
before raising `frames` when you want quality cheaply.
"""
import argparse, json, os, sys, time, urllib.error, urllib.request

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
UNET = os.environ.get("WAN_UNET", "Wan2_2-TI2V-5B-Turbo-Q4_K_M.gguf")
TE = os.environ.get("WAN_TE", "umt5-xxl-encoder-Q4_K_M.gguf")
VAE = os.environ.get("WAN_VAE", "wan2.2_vae.safetensors")


def graph(prompt, neg, w, h, frames, steps, seed, prefix, fps, tiled=False):
    # Wan's temporal VAE needs length = 4n+1
    frames = max(5, ((frames - 1) // 4) * 4 + 1)
    decode = ({"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["7", 0], "vae": ["3", 0], "tile_size": 256, "overlap": 64,
                          "temporal_size": 32, "temporal_overlap": 8}}
              if tiled else
              {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}})
    return frames, {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": UNET}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": TE, "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["2", 0]}},
        "6": {"class_type": "WanImageToVideo", "inputs": {"positive": ["4", 0], "negative": ["5", 0], "vae": ["3", 0],
                                                          "width": int(w), "height": int(h),
                                                          "length": frames, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["6", 0], "negative": ["6", 1],
                                                   "latent_image": ["6", 2], "seed": int(seed), "steps": int(steps),
                                                   "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                                                   "denoise": 1.0}},
        "8": decode,
        "9": {"class_type": "SaveWEBM", "inputs": {"images": ["8", 0], "filename_prefix": prefix,
                                                   "codec": "vp9", "fps": int(fps), "crf": 32}},
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--neg", default="blurry, static, watermark, text, distortion, warping, extra limbs")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=98765)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--prefix", default="wan")
    ap.add_argument("--out", default=None)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--tiled", action="store_true", help="decode with VAEDecodeTiled (lower VRAM, longer clips)")
    a = ap.parse_args()

    frames, g = graph(a.prompt, a.neg, a.width, a.height, a.frames, a.steps, a.seed, a.prefix, a.fps, a.tiled)
    body = json.dumps({"prompt": g, "client_id": "wan_cli"}).encode()
    req = urllib.request.Request(BASE + "/prompt", body, {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    except urllib.error.HTTPError as e:
        print(json.dumps({"error": e.read().decode()[:800]}))
        return 1

    t0 = time.time()
    while time.time() - t0 < a.timeout:
        hist = json.load(urllib.request.urlopen(BASE + "/history/" + pid))
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                print(json.dumps({"error": str(st)[:600]}))
                return 1
            if st.get("status_str") == "success":
                files = []
                for o in hist[pid]["outputs"].values():
                    for k in ("images", "gifs", "video"):
                        files += o.get(k, [])
                if not files:
                    print(json.dumps({"error": "no output"}))
                    return 1
                im = files[0]
                q = "?filename=%s&subfolder=%s&type=%s" % (im["filename"], im.get("subfolder", ""),
                                                           im.get("type", "output"))
                blob = urllib.request.urlopen(BASE + "/view" + q).read()
                out = a.out or "/tmp/%s.webm" % im["filename"].rsplit(".", 1)[0]
                os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
                open(out, "wb").write(blob)
                print(json.dumps({"seconds": round(time.time() - t0, 1), "frames": frames,
                                  "res": "%dx%d" % (a.width, a.height), "steps": a.steps,
                                  "out": out, "bytes": len(blob)}))
                return 0
        time.sleep(2.0)
    print(json.dumps({"error": "timeout after %ss" % a.timeout}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
