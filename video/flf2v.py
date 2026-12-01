"""Wan 2.1 FLF2V (first-last-frame) segment -- the seam-controlled version of the chain.

Instead of only inheriting the previous segment's last frame, FLF2V is given BOTH ends, so segment N+1
starts on exactly the image segment N ended on, and you can also aim the shot at a target end frame.
That removes the guesswork at the seam; the remaining risk is the model re-inventing high-frequency
detail (water spray) between the two anchors.

Note on the distill LoRA: the Lightx2v 480p i2v distill was trained for wan2.1-i2v-14b-480p, NOT for
flf2v-720p. Applying it here is an experiment -- if output degrades, drop --lora and raise --steps.
"""
import argparse, json, os, shutil, time, urllib.error, urllib.request

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
IN_DIR = "/home/user/ComfyUI/input"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--neg", default="static, still image, motionless, frozen, blurry, watermark, text")
    ap.add_argument("--unet", default="wan2.1-flf2v-14b-720p-Q3_K_M.gguf")
    ap.add_argument("--lora", default="")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=6060)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--out", default="/tmp/bench/flf2v.webm")
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()

    s_name, e_name = "flf_start.png", "flf_end.png"
    shutil.copy(a.start, os.path.join(IN_DIR, s_name))
    shutil.copy(a.end, os.path.join(IN_DIR, e_name))
    frames = max(5, ((a.frames - 1) // 4) * 4 + 1)

    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": a.unet}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": "umt5-xxl-encoder-Q4_K_M.gguf", "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": s_name}},
        "5": {"class_type": "LoadImage", "inputs": {"image": e_name}},
        "6": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "7": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["6", 0], "image": ["4", 0], "crop": "center"}},
        "8": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["6", 0], "image": ["5", 0], "crop": "center"}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": a.prompt, "clip": ["2", 0]}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"text": a.neg, "clip": ["2", 0]}},
        "11": {"class_type": "WanFirstLastFrameToVideo",
               "inputs": {"positive": ["9", 0], "negative": ["10", 0], "vae": ["3", 0],
                          "width": a.width, "height": a.height, "length": frames, "batch_size": 1,
                          "clip_vision_start_image": ["7", 0], "clip_vision_end_image": ["8", 0],
                          "start_image": ["4", 0], "end_image": ["5", 0]}},
        "13": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["12", 0] if a.lora else ["1", 0], "shift": a.shift}},
        "14": {"class_type": "KSampler",
               "inputs": {"model": ["13", 0], "positive": ["11", 0], "negative": ["11", 1],
                          "latent_image": ["11", 2], "seed": a.seed, "steps": a.steps, "cfg": a.cfg,
                          "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "15": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["14", 0], "vae": ["3", 0], "tile_size": 256, "overlap": 64,
                          "temporal_size": 32, "temporal_overlap": 8}},
        "16": {"class_type": "SaveWEBM", "inputs": {"images": ["15", 0], "filename_prefix": "flf2v",
                                                    "codec": "vp9", "fps": a.fps, "crf": 30}},
    }
    if a.lora:
        g["12"] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"model": ["1", 0], "lora_name": a.lora, "strength_model": a.strength}}

    body = json.dumps({"prompt": g, "client_id": "flf2v"}).encode()
    req = urllib.request.Request(BASE + "/prompt", body, {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    except urllib.error.HTTPError as e:
        print(json.dumps({"error": e.read().decode()[:700]})); return 1

    t0 = time.time()
    while time.time() - t0 < a.timeout:
        h = json.load(urllib.request.urlopen(BASE + "/history/" + pid))
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                print(json.dumps({"error": str(st)[:500]})); return 1
            if st.get("status_str") == "success":
                for o in h[pid]["outputs"].values():
                    for k in ("images", "gifs", "video"):
                        for im in o.get(k, []):
                            q = "?filename=%s&subfolder=%s&type=%s" % (im["filename"], im.get("subfolder", ""), im.get("type", "output"))
                            blob = urllib.request.urlopen(BASE + "/view" + q).read()
                            open(a.out, "wb").write(blob)
                            print(json.dumps({"seconds": round(time.time() - t0, 1), "frames": frames,
                                              "steps": a.steps, "unet": a.unet, "lora": a.lora or None,
                                              "res": "%dx%d" % (a.width, a.height), "out": a.out,
                                              "bytes": len(blob)}))
                            return 0
            break
        time.sleep(2.0)
    print(json.dumps({"error": "timeout"})); return 1


if __name__ == "__main__":
    raise SystemExit(main())
