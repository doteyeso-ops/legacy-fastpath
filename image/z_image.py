"""Z-Image-Turbo (6B, CFG-free) stills — the efficient keyframe generator.

Why this model on a P100: it runs 8 DiT forwards at cfg 1.0 with no second guidance pass, on 6.15 B
parameters, which is the cheapest useful image model in the current trending list. Keyframes feed the
directed-chain video pipeline, so cutting still cost in half speeds every clip downstream.

Graph mirrors the official ComfyUI template image_z_image_turbo.json, with UnetLoaderGGUF in place of
UNETLoader: CLIPLoader(qwen_3_4b, lumina2) -> CLIPTextEncode + ConditioningZeroOut -> EmptySD3LatentImage
-> KSampler(res_multistep/simple, 8 steps, cfg 1.0) -> VAEDecode(ae.safetensors) -> SaveImage.
"""
import argparse, json, os, time, urllib.error, urllib.request

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")


def graph(a):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": a.unet}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": a.te, "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": a.vae}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": a.prompt, "clip": ["2", 0]}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "EmptySD3LatentImage",
              "inputs": {"width": a.width, "height": a.height, "batch_size": 1}},
        "7": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
                         "seed": a.seed, "steps": a.steps, "cfg": a.cfg,
                         "sampler_name": a.sampler, "scheduler": a.scheduler, "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "zimg"}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--unet", default="z_image_turbo-Q8_0.gguf")
    ap.add_argument("--te", default="qwen_3_4b_fp8_mixed.safetensors")
    ap.add_argument("--vae", default="ae.safetensors")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--sampler", default="res_multistep")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--seed", type=int, default=424242)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()

    tag = "zimg-%d" % int(time.time())
    body = json.dumps({"prompt": graph(a), "client_id": tag}).encode()
    req = urllib.request.Request(BASE + "/prompt", body, {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    except urllib.error.HTTPError as e:
        print(json.dumps({"error": e.read().decode()[:1500]})); return 1

    t0, files = time.time(), []
    while time.time() - t0 < a.timeout:
        h = json.load(urllib.request.urlopen(BASE + "/history/" + pid))
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                print(json.dumps({"error": str(msgs)[:1500], "seconds": round(time.time() - t0, 1)})); return 1
            if st.get("status_str") == "success":
                for o in h[pid]["outputs"].values():
                    files += o.get("images", [])
                break
        time.sleep(1.5)
    if not files:
        print(json.dumps({"error": "no output", "seconds": round(time.time() - t0, 1)})); return 1

    im = files[0]
    q = "?filename=%s&subfolder=%s&type=%s" % (im["filename"], im.get("subfolder", ""), im.get("type", "output"))
    blob = urllib.request.urlopen(BASE + "/view" + q).read()
    open(a.out, "wb").write(blob)
    print(json.dumps({"seconds": round(time.time() - t0, 1), "res": "%dx%d" % (a.width, a.height),
                      "steps": a.steps, "unet": a.unet, "bytes": len(blob), "out": a.out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
