#!/usr/bin/env python3
"""One command: prompt -> still (Qwen-Image) -> animated clip (Wan 2.1 I2V) on the P100.

    python3 make_clip.py --prompt "red fire hydrant, heavy rain, water blasting from the cap" \
        --seconds 2 --profile fast --out /tmp/hydrant.webm

Profiles, measured on this box (Tesla P100 16GB, ComfyUI :8188):
  fast     4 steps, cfg 1.0, shift 5.0, Lightx2v distill LoRA   33f/832x480 = 398 s   (real motion)
  quality  20 steps, cfg 5.5, shift 8.0, base weights            33f/832x480 = ~40 min (est)

Frame counts are snapped to 4n+1 (Wan's temporal VAE). 33 frames = 2.1 s at 16 fps, 81 = 5.1 s.

Why this shape:
  * The still comes from Qwen-Image 2.1 (20B) because SDXL invents hydrant hardware and Qwen does not.
  * The clip comes from wan2.1-i2v-14b (true I2V) because Wan 2.2 TI2V-5B-Turbo silently ignores image
    conditioning at any length -- it produced a different scene at 33 and 121 frames.
  * cfg 1.0 on BASE weights is the documented static trap; the distill LoRA is what makes 4 steps move.
  * Tiled VAE decode is a memory lever (13.2 GB -> ~6 GB), not a speed lever.
"""
import argparse, json, os, shutil, sys, time, urllib.error, urllib.request

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
IN_DIR = "/home/user/ComfyUI/input"
QWEN_UNET = "qwen-image-2.1-turbo-Q4_K_M.gguf"
QWEN_TE = "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"
QWEN_VAE = "qwen_image_2.1_vae_bf16.safetensors"
WAN_UNET = "wan2.1-i2v-14b-480p-Q4_K_M.gguf"
WAN_VAE = "wan_2.1_vae.safetensors"
WAN_TE = "umt5-xxl-encoder-Q4_K_M.gguf"
CLIP_VISION = "clip_vision_h.safetensors"
DISTILL = "lightx2v_i2v14b_480p_rank64.safetensors"


def post(graph, tag):
    body = json.dumps({"prompt": graph, "client_id": tag}).encode()
    req = urllib.request.Request(BASE + "/prompt", body, {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))["prompt_id"], None
    except urllib.error.HTTPError as e:
        return None, e.read().decode()[:600]


def wait(pid, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = json.load(urllib.request.urlopen(BASE + "/history/" + pid))
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                return None, [], st
            if st.get("status_str") == "success":
                files = []
                for o in h[pid]["outputs"].values():
                    for k in ("images", "gifs", "video"):
                        files += o.get(k, [])
                return time.time() - t0, files, st
        time.sleep(2.0)
    return None, [], {"status_str": "timeout"}


def grab(im, out):
    q = "?filename=%s&subfolder=%s&type=%s" % (im["filename"], im.get("subfolder", ""), im.get("type", "output"))
    blob = urllib.request.urlopen(BASE + "/view" + q).read()
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    open(out, "wb").write(blob)
    return len(blob)


def still_graph(prompt, neg, seed, w, h):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": QWEN_UNET}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": QWEN_TE, "type": "qwen_image"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": QWEN_VAE}},
        "4": {"class_type": "TextEncodeQwenImage21",
              "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "negative_prompt": neg,
                         "resolution": 1024}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1],
                                                   "latent_image": ["5", 0], "seed": seed, "steps": 10, "cfg": 1.0,
                                                   "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "mkclip_still"}},
    }


def clip_graph(image_name, prompt, neg, seed, frames, profile, w, h, fps):
    steps, cfg, shift = (4, 1.0, 5.0) if profile == "fast" else (20, 5.5, 8.0)
    model_src = ["10", 0] if profile == "fast" else ["1", 0]
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": WAN_UNET}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": WAN_TE, "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": WAN_VAE}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "5": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}},
        "6": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["5", 0], "image": ["4", 0], "crop": "center"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["2", 0]}},
        "9": {"class_type": "WanImageToVideo",
              "inputs": {"positive": ["7", 0], "negative": ["8", 0], "vae": ["3", 0],
                         "width": w, "height": h, "length": frames, "batch_size": 1,
                         "clip_vision_output": ["6", 0], "start_image": ["4", 0]}},
        "11": {"class_type": "ModelSamplingSD3", "inputs": {"model": model_src, "shift": shift}},
        "12": {"class_type": "KSampler",
               "inputs": {"model": ["11", 0], "positive": ["9", 0], "negative": ["9", 1], "latent_image": ["9", 2],
                          "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
                          "scheduler": "simple", "denoise": 1.0}},
        "13": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["12", 0], "vae": ["3", 0], "tile_size": 256, "overlap": 64,
                          "temporal_size": 32, "temporal_overlap": 8}},
        "14": {"class_type": "SaveWEBM", "inputs": {"images": ["13", 0], "filename_prefix": "mkclip",
                                                    "codec": "vp9", "fps": fps, "crf": 30}},
    }
    if profile == "fast":
        g["10"] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"model": ["1", 0], "lora_name": DISTILL, "strength_model": 1.0}}
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True, help="what the clip should show, motion included")
    ap.add_argument("--still-prompt", default=None, help="prompt for the still (defaults to --prompt)")
    ap.add_argument("--neg", default="static, still image, motionless, frozen, blurry, watermark, text")
    ap.add_argument("--still", default=None, help="use this image instead of generating one")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--profile", choices=["fast", "quality"], default="fast")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=6060)
    ap.add_argument("--out", default="/tmp/clip.webm")
    ap.add_argument("--still-out", default=None)
    a = ap.parse_args()

    frames = int(round(a.seconds * a.fps))
    frames = max(5, ((frames - 1) // 4) * 4 + 1)

    if a.still:
        still_path = a.still
    else:
        pid, err = post(still_graph(a.still_prompt or a.prompt, "blurry, deformed hardware, watermark, text",
                                    a.seed, 1216, 928), "mkstill")
        if err:
            print(json.dumps({"stage": "still", "error": err})); return 1
        secs, files, st = wait(pid, 1800)
        if secs is None:
            print(json.dumps({"stage": "still", "error": str(st)[:300]})); return 1
        still_path = a.still_out or "/tmp/mkclip_still.png"
        grab(files[0], still_path)
        print(json.dumps({"stage": "still", "seconds": round(secs, 1), "path": still_path}), flush=True)

    img_name = "mkclip_start.png"
    shutil.copy(still_path, os.path.join(IN_DIR, img_name))

    pid, err = post(clip_graph(img_name, a.prompt, a.neg, a.seed, frames, a.profile, a.width, a.height, a.fps), "mkclip")
    if err:
        print(json.dumps({"stage": "clip", "error": err})); return 1
    secs, files, st = wait(pid, 5400)
    if secs is None:
        print(json.dumps({"stage": "clip", "error": str(st)[:300]})); return 1
    size = grab(files[0], a.out)
    print(json.dumps({"stage": "clip", "seconds": round(secs, 1), "frames": frames, "profile": a.profile,
                      "out": a.out, "bytes": size}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
