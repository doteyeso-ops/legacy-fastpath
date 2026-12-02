"""Wan 2.2 I2V-A14B (MoE, 2x14B) on a single 16GB P100 — two-stage high/low noise sampling.

The A14B is not 2x the compute of a dense 14B: it ships as two 14B experts and switches by timestep, so
each step runs one expert at a time (14B active). That is what makes it viable on 16GB at all — the
*inactive* expert waits in system RAM. This script drives both stages with the matching lightx2v 4-step
distill LoRA for each expert, which is the only way 4 steps makes sense on these weights.

  high_noise expert  --2 steps-->  latent  --2 steps-->  low_noise expert  --> VAE decode

Usage:
  python a14b_i2v.py --image qwf_7.png --prompt "..." --frames 33 --width 832 --height 480 \
      --steps 4 --split 2 --out /tmp/bench/a14b.webm
"""
import argparse, json, os, shutil, time, urllib.error, urllib.request

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
IN_DIR = "/home/user/ComfyUI/input"
HI = "high_noise/Wan2.2-I2V-A14B-HighNoise-Q3_K_M.gguf"
LO = "low_noise/Wan2.2-I2V-A14B-LowNoise-Q3_K_M.gguf"
LORA_HI = "Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_rank64_fp16.safetensors"
LORA_LO = "Wan_2_2_I2V_A14B_LOW_lightx2v_4step_rank64_fp16.safetensors"


def build(a, img_name):
    sched = "simple" if a.steps <= 6 else "karras"
    g = {
        "1": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": "umt5-xxl-encoder-Q4_K_M.gguf", "type": "wan"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "3": {"class_type": "LoadImage", "inputs": {"image": img_name}},
        "4": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "5": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["4", 0], "image": ["3", 0], "crop": "center"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": a.prompt, "clip": ["1", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": a.negative, "clip": ["1", 0]}},
        "8": {"class_type": "WanImageToVideo",
              "inputs": {"positive": ["6", 0], "negative": ["7", 0], "vae": ["2", 0],
                         "width": a.width, "height": a.height, "length": a.frames, "batch_size": 1,
                         "clip_vision_output": ["5", 0], "start_image": ["3", 0]}},
        "9": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": HI}},
        "10": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["9", 0], "lora_name": a.lora_hi, "strength_model": a.lora_strength}},
        "11": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["10", 0], "shift": a.shift}},
        "12": {"class_type": "KSamplerAdvanced",
               "inputs": {"model": ["11", 0], "positive": ["8", 0], "negative": ["8", 1], "latent_image": ["8", 2],
                          "add_noise": "enable", "noise_seed": a.seed, "steps": a.steps, "cfg": a.cfg,
                          "sampler_name": a.sampler, "scheduler": sched,
                          "start_at_step": 0, "end_at_step": a.split, "return_with_leftover_noise": "enable"}},
        "13": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": LO}},
        "14": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["13", 0], "lora_name": a.lora_lo, "strength_model": a.lora_strength}},
        "15": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["14", 0], "shift": a.shift}},
        "16": {"class_type": "KSamplerAdvanced",
               "inputs": {"model": ["15", 0], "positive": ["8", 0], "negative": ["8", 1], "latent_image": ["12", 0],
                          "add_noise": "disable", "noise_seed": a.seed, "steps": a.steps, "cfg": a.cfg,
                          "sampler_name": a.sampler, "scheduler": sched,
                          "start_at_step": a.split, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "17": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["16", 0], "vae": ["2", 0], "tile_size": 256, "overlap": 64,
                          "temporal_size": 32, "temporal_overlap": 8}},
        "18": {"class_type": "SaveWEBM", "inputs": {"images": ["17", 0], "filename_prefix": "a14b",
                                                    "codec": "vp9", "fps": a.fps, "crf": a.crf}},
    }
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default="blurry, static, frozen, deformed, watermark, text, low quality")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--split", type=int, default=2, help="step at which high_noise hands off to low_noise")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--lora-hi", default=LORA_HI)
    ap.add_argument("--lora-lo", default=LORA_LO)
    ap.add_argument("--timeout", type=int, default=5400)
    a = ap.parse_args()

    frames = max(5, ((a.frames - 1) // 4) * 4 + 1)
    a.frames = frames
    img_name = "a14b_src.png"
    shutil.copy(a.image, os.path.join(IN_DIR, img_name))

    tag = "a14b-%d" % int(time.time())
    body = json.dumps({"prompt": build(a, img_name), "client_id": tag}).encode()
    req = urllib.request.Request(BASE + "/prompt", body, {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    except urllib.error.HTTPError as e:
        print(json.dumps({"error": e.read().decode()[:1200]})); return 1

    t0, files = time.time(), []
    while time.time() - t0 < a.timeout:
        h = json.load(urllib.request.urlopen(BASE + "/history/" + pid))
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                print(json.dumps({"error": str(msgs)[:1200], "seconds": round(time.time() - t0, 1)})); return 1
            if st.get("status_str") == "success":
                for o in h[pid]["outputs"].values():
                    for k in ("images", "gifs"):
                        files += o.get(k, [])
                break
        time.sleep(2)
    if not files:
        print(json.dumps({"error": "no output"})); return 1

    im = files[0]
    q = "?filename=%s&subfolder=%s&type=%s" % (im["filename"], im.get("subfolder", ""), im.get("type", "output"))
    blob = urllib.request.urlopen(BASE + "/view" + q).read()
    open(a.out, "wb").write(blob)
    print(json.dumps({"seconds": round(time.time() - t0, 1), "frames": frames, "steps": a.steps,
                      "split": a.split, "res": "%dx%d" % (a.width, a.height), "unet": "A14B-Q3_K_M",
                      "bytes": len(blob), "out": a.out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
