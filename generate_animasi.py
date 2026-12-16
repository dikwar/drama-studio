import os
import io
import re
import json
import math
import time
import wave
import base64
import random
import asyncio
import textwrap
import urllib.parse
import subprocess
import cv2
import numpy as np
import requests
import edge_tts
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFilter
from huggingface_hub import InferenceClient
from moviepy.editor import (
    VideoFileClip,
    AudioFileClip,
    concatenate_videoclips,
    vfx,
)

TOPIC = os.getenv("TOPIC", "Petualangan anak desa menemukan lentera ajaib di hutan malam")
STYLE = os.getenv("STYLE", "3D Pixar Disney animation style, vibrant lighting, expressive character, 8k")
VOICE = os.getenv("VOICE", "id-ID-GadisNeural")
ASPECT_RATIO = os.getenv("ASPECT_RATIO", "9:16")
SCENE_COUNT = max(2, min(int(os.getenv("SCENE_COUNT", "4")), 8))
BGM_MOOD = os.getenv("BGM_MOOD", "warm").lower()
CUSTOM_STORYBOARD = os.getenv("CUSTOM_STORYBOARD", "").strip()

GROQ_KEYS = [k.strip() for k in os.getenv("GROQ_API_KEY", "").split(",") if k.strip()]
GEMINI_KEYS = [k.strip() for k in os.getenv("GEMINI_API_KEY", "").split(",") if k.strip()]
HF_KEYS = [k.strip() for k in os.getenv("HF_TOKEN", "").split(",") if k.strip()]

WIDTH, HEIGHT = (720, 1280) if ASPECT_RATIO == "9:16" else (1280, 720)
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HEADERS_BROWSER = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
}


# ==========================================
# 1. STORYBOARD DUAL-POSE (5-LAPIS ANTI-LIMIT)
# ==========================================
def extract_json_object(raw_text):
    text = raw_text.strip()
    if "```" in text:
        for p in text.split("```"):
            p_clean = p.strip()
            if p_clean.startswith("json"):
                p_clean = p_clean[4:].strip()
            if p_clean.startswith("{") and p_clean.endswith("}"):
                text = p_clean
                break
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    return json.loads(text)


def build_offline_fallback_storyboard(topic, count):
    clean_topic = re.sub(r"\s+", " ", topic).strip()
    templates = [
        {
            "narration": f"Kisah bermula tentang {clean_topic} yang penuh keajaiban.",
            "visual_prompt": f"standing at the entrance of a scenic glowing path looking ahead with curiosity, {clean_topic}",
            "visual_prompt_end": f"stepping forward with wide amazed eyes and hand raised toward a glowing light, {clean_topic}",
            "motion_prompt": "Character steps forward curiously as breeze blows hair, smooth camera push in",
        },
        {
            "narration": "Langkah demi langkah dilewati meski tantangan mulai menghadang.",
            "visual_prompt": f"walking bravely through a dramatic atmospheric landscape with volumetric sunbeams, {clean_topic}",
            "visual_prompt_end": f"running dynamically forward with determined expression and wind blowing clothes, {clean_topic}",
            "motion_prompt": "Character moves forward dynamically with expressive action, cinematic parallax",
        },
        {
            "narration": "Sebuah cahaya harapan akhirnya menerangi jalan yang dicari.",
            "visual_prompt": f"looking closely at a radiant golden magical orb floating in front, {clean_topic}",
            "visual_prompt_end": f"smiling brightly as golden magic particles swirl around hands, {clean_topic}",
            "motion_prompt": "Glowing light particles rise around character, expressive joyful reaction",
        },
        {
            "narration": "Perjalanan berharga yang membawa kebahagiaan tak terlupakan.",
            "visual_prompt": f"looking peacefully toward a vibrant golden sunset horizon, {clean_topic}",
            "visual_prompt_end": f"smiling warmly at the camera with wind gently blowing hair under sunset sky, {clean_topic}",
            "motion_prompt": "Character smiles warmly while clouds drift slowly in the background",
        },
    ]
    scenes = [templates[i % len(templates)] for i in range(count)]
    return {
        "title": clean_topic[:60],
        "character_sheet": "A charming young adventurer with expressive big eyes, detailed outfit, dynamic hair, warm cinematic rim lighting",
        "scenes": scenes,
    }


def generate_storyboard():
    if CUSTOM_STORYBOARD:
        try:
            manual_data = json.loads(CUSTOM_STORYBOARD)
            if isinstance(manual_data.get("scenes"), list) and len(manual_data["scenes"]) > 0:
                print(f"[Naskah] Menggunakan Storyboard Manual ({len(manual_data['scenes'])} adegan)")
                return manual_data
        except Exception as e:
            print(f"[Naskah] JSON manual dilewati ({e}), beralih ke generator AI...")

    system_prompt = (
        "Kamu adalah sutradara animasi profesional. Buat storyboard video pendek dalam format JSON valid.\n"
        "Aturan wajib:\n"
        "1. 'character_sheet': deskripsi fisik karakter utama dalam bahasa Inggris yang detail (warna baju, rambut, wajah, ciri khas) agar konsisten di semua adegan.\n"
        f"2. 'scenes': array berisi tepat {SCENE_COUNT} objek adegan berurutan (pembuka, aksi, klimaks, penutup).\n"
        "3. Tiap adegan wajib memiliki:\n"
        "   - 'narration': narasi bahasa Indonesia yang emosional dan alami, maksimal 14 kata.\n"
        "   - 'visual_prompt': deskripsi bahasa Inggris POSE AWAL adegan (karakter di tengah frame, ekspresi awal, latar detail).\n"
        "   - 'visual_prompt_end': deskripsi bahasa Inggris POSE LANJUTAN di akhir adegan (latar & baju sama, tetapi ekspresi wajah/gerakan tangan/posisi tubuh karakter berubah aktif).\n"
        "   - 'motion_prompt': deskripsi bahasa Inggris gerakan karakter & kamera.\n"
        "Format JSON:\n"
        '{"title": "...", "character_sheet": "...", "scenes": [{"narration": "...", "visual_prompt": "...", "visual_prompt_end": "...", "motion_prompt": "..."}]}'
    )
    user_prompt = f"Buat cerita animasi yang menyentuh, hidup, dan menarik tentang: {TOPIC}"

    # Jalur 1: Groq
    groq_models = [
        "llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.1-8b-instant",
    ]
    for idx, key in enumerate(GROQ_KEYS):
        for model in groq_models:
            try:
                res = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "response_format": {"type": "json_object"},
                        "temperature": 0.75,
                    },
                    timeout=45,
                )
                res.raise_for_status()
                data = extract_json_object(res.json()["choices"][0]["message"]["content"])
                if data.get("scenes"):
                    print(f"[Naskah] Berhasil via Groq ({model}, Key #{idx + 1})")
                    return data
            except Exception as e:
                print(f"[Groq] {model} Key #{idx + 1} dilewati: {e}")

    # Jalur 2: Google Gemini
    gemini_models = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    for idx, key in enumerate(GEMINI_KEYS):
        for model in gemini_models:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
                res = requests.post(
                    url,
                    headers={"Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.75},
                    },
                    timeout=45,
                )
                res.raise_for_status()
                raw_text = res.json()["candidates"][0]["content"]["parts"][0]["text"]
                data = extract_json_object(raw_text)
                if data.get("scenes"):
                    print(f"[Naskah] Berhasil via Gemini ({model}, Key #{idx + 1})")
                    return data
            except Exception as e:
                print(f"[Gemini] {model} Key #{idx + 1} dilewati: {e}")

    # Jalur 3: Hugging Face Serverless Text
    for idx, key in enumerate(HF_KEYS):
        for hf_llm in ["Qwen/Qwen2.5-72B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]:
            try:
                client = InferenceClient(token=key)
                out = client.chat_completion(
                    model=hf_llm,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=1400,
                )
                data = extract_json_object(out.choices[0].message.content)
                if data.get("scenes"):
                    print(f"[Naskah] Berhasil via HuggingFace ({hf_llm})")
                    return data
            except Exception as e:
                print(f"[HF-LLM] {hf_llm} Key #{idx + 1} dilewati: {e}")

    # Jalur 4: Pollinations Free Text
    try:
        res = requests.post(
            "https://text.pollinations.ai/openai",
            headers={"Content-Type": "application/json"},
            json={
                "model": "openai",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=45,
        )
        if res.status_code == 200:
            data = extract_json_object(res.json()["choices"][0]["message"]["content"])
            if data.get("scenes"):
                print("[Naskah] Berhasil via Pollinations Free LLM")
                return data
    except Exception as e:
        print(f"[Pollinations-LLM] Dilewati: {e}")

    print("[Naskah] Beralih ke Offline Story Engine.")
    return build_offline_fallback_storyboard(TOPIC, SCENE_COUNT)


# ==========================================
# 2. DUBBING SUARA + EKSTRAKSI AMPLITUDO
# ==========================================
async def _edge_tts_save(text, voice_name, output_path):
    communicate = edge_tts.Communicate(text, voice_name, rate="+4%")
    await communicate.save(output_path)


def generate_guaranteed_tts(text, output_path):
    voices_to_try = [VOICE, "id-ID-GadisNeural" if VOICE != "id-ID-GadisNeural" else "id-ID-ArdiNeural"]

    for v in voices_to_try:
        for attempt in range(2):
            try:
                asyncio.run(_edge_tts_save(text, v, output_path))
                if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
                    return
            except Exception as e:
                print(f"[Edge-TTS] {v} percobaan {attempt + 1} gagal: {e}")
                time.sleep(1.2)

    try:
        tts = gTTS(text=text, lang="id", slow=False)
        tts.save(output_path)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
            return
    except Exception as e:
        print(f"[gTTS] Gagal: {e}")

    est_dur = max(2.5, len(text.split()) * 0.45)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", str(est_dur), output_path],
        check=True,
    )


def extract_audio_envelope(audio_path, total_frames):
    """Membaca energi suara narator tiap frame agar gerakan karakter sinkron dengan ucapan."""
    try:
        cmd = ["ffmpeg", "-y", "-i", audio_path, "-ac", "1", "-ar", "8000", "-f", "s16le", "pipe:1"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        samples = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32)
        if len(samples) < total_frames:
            return np.zeros(total_frames, dtype=np.float32)

        chunks = np.array_split(np.abs(samples), total_frames)
        env = np.array([c.mean() for c in chunks], dtype=np.float32)
        max_val = env.max()
        if max_val > 0:
            env = env / max_val
        kernel = np.ones(5, dtype=np.float32) / 5.0
        return np.convolve(env, kernel, mode="same")
    except Exception:
        return np.zeros(total_frames, dtype=np.float32)


# ==========================================
# 3. VALIDASI GAMBAR ANTI-HITAM & ANTI-BANNER
# ==========================================
def save_if_valid_image(raw_bytes, output_path):
    try:
        if not raw_bytes or len(raw_bytes) < 7000:
            return False
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        w, h = img.size

        # Tolak gambar kotak 1:1 (indikasi banner peringatan limit saat meminta 9:16 atau 16:9)
        if abs(w - h) < 25:
            print(f"[Validasi] Ditolak (gambar kotak {w}x{h}, indikasi banner limit)")
            return False

        arr = np.array(img, dtype=np.float32)
        mean_brightness = arr.mean()
        std_contrast = arr.std()
        pure_black_ratio = np.mean(arr < 10.0)
        pure_white_ratio = np.mean(arr > 246.0)

        if mean_brightness < 16.0 or std_contrast < 14.0:
            print(f"[Validasi] Ditolak (terlalu gelap/polos: mean={mean_brightness:.1f})")
            return False
        if pure_black_ratio > 0.72 or pure_white_ratio > 0.70:
            print("[Validasi] Ditolak (terdeteksi layar kosong/banner error)")
            return False

        img = img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        img.save(output_path, format="JPEG", quality=94)
        return True
    except Exception as e:
        print(f"[Validasi] Gagal membaca gambar: {e}")
        return False


# ==========================================
# 4. GENERATOR GAMBAR 4-TIER GRATIS
# ==========================================
def draw_illustrated_fallback_scene(output_path, seed):
    rng = random.Random(seed)
    themes = [
        {"sky_top": (18, 32, 78), "sky_bot": (88, 128, 218), "hill1": (26, 48, 96), "hill2": (15, 28, 62), "orb": (255, 245, 200)},
        {"sky_top": (68, 24, 92), "sky_bot": (236, 128, 108), "hill1": (74, 32, 86), "hill2": (42, 18, 54), "orb": (255, 224, 150)},
        {"sky_top": (14, 62, 68), "sky_bot": (78, 186, 162), "hill1": (18, 78, 76), "hill2": (10, 46, 48), "orb": (235, 255, 225)},
    ]
    th = rng.choice(themes)
    canvas = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)

    for y in range(HEIGHT):
        t = y / HEIGHT
        r = int(th["sky_top"][0] * (1 - t) + th["sky_bot"][0] * t)
        g = int(th["sky_top"][1] * (1 - t) + th["sky_bot"][1] * t)
        b = int(th["sky_top"][2] * (1 - t) + th["sky_bot"][2] * t)
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

    for _ in range(55):
        sx, sy = rng.randint(20, WIDTH - 20), rng.randint(20, int(HEIGHT * 0.65))
        sr = rng.randint(1, 3)
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 252, 230))

    ox, oy = WIDTH // 2, int(HEIGHT * 0.34)
    orb_r = int(min(WIDTH, HEIGHT) * 0.14)
    draw.ellipse([ox - orb_r, oy - orb_r, ox + orb_r, oy + orb_r], fill=th["orb"])
    draw.ellipse([-WIDTH * 0.3, int(HEIGHT * 0.62), WIDTH * 0.9, int(HEIGHT * 1.15)], fill=th["hill1"])
    draw.ellipse([WIDTH * 0.1, int(HEIGHT * 0.66), WIDTH * 1.3, int(HEIGHT * 1.20)], fill=th["hill2"])

    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=1.0))
    canvas.save(output_path, format="JPEG", quality=94)


def generate_guaranteed_image(prompt, output_path, seed):
    encoded = urllib.parse.quote(prompt)

    # Tier 1: Pollinations AI (flux & turbo tanpa enhance=true agar tidak timeout)
    for model in ["flux", "turbo"]:
        for attempt in range(2):
            try:
                url = (
                    f"https://image.pollinations.ai/prompt/{encoded}"
                    f"?width={WIDTH}&height={HEIGHT}&seed={seed + attempt * 13}&nologo=true&model={model}"
                )
                r = requests.get(url, headers=HEADERS_BROWSER, timeout=55)
                ctype = r.headers.get("Content-Type", "")
                if r.status_code == 200 and "image" in ctype:
                    if save_if_valid_image(r.content, output_path):
                        print(f"[Gambar] Berhasil via Pollinations ({model})")
                        return True
            except Exception as e:
                print(f"[Pollinations-{model}] Percobaan {attempt + 1} gagal: {e}")
            time.sleep(1.2)

    # Tier 2: Hugging Face Free Serverless
    for idx, key in enumerate(HF_KEYS):
        for hf_model in ["black-forest-labs/FLUX.1-schnell", "stabilityai/stable-diffusion-xl-base-1.0"]:
            try:
                client = InferenceClient(token=key)
                pil_img = client.text_to_image(prompt, model=hf_model)
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                if save_if_valid_image(buf.getvalue(), output_path):
                    print(f"[Gambar] Berhasil via HuggingFace ({hf_model})")
                    return True
            except Exception as e:
                print(f"[HF-T2I] Key #{idx + 1} ({hf_model}) dilewati: {e}")

    # Tier 3: Stable Horde Anonymous Grid (Ukuran 512x768 / 768x512 = antrean worker tercepat)
    try:
        print("[Gambar] Mencoba Stable Horde Free Grid...")
        sh_w, sh_h = (512, 768) if ASPECT_RATIO == "9:16" else (768, 512)
        sh_headers = {"apikey": "0000000000", "Client-Agent": "AnimasiStudioPro:6.0:github"}
        submit = requests.post(
            "https://stablehorde.net/api/v2/generate/async",
            headers=sh_headers,
            json={
                "prompt": prompt,
                "params": {"width": sh_w, "height": sh_h, "steps": 18, "n": 1},
                "nsfw": False,
                "censor_nsfw": True,
            },
            timeout=25,
        )
        if submit.status_code in (200, 202):
            job_id = submit.json()["id"]
            for _ in range(22):
                time.sleep(3.5)
                chk = requests.get(f"https://stablehorde.net/api/v2/generate/check/{job_id}", timeout=20).json()
                if chk.get("done"):
                    st = requests.get(f"https://stablehorde.net/api/v2/generate/status/{job_id}", timeout=20).json()
                    img_data = st["generations"][0]["img"]
                    raw = requests.get(img_data, timeout=30).content if img_data.startswith("http") else base64.b64decode(img_data)
                    if save_if_valid_image(raw, output_path):
                        print("[Gambar] Berhasil via Stable Horde Free Grid!")
                        return True
                    break
    except Exception as e:
        print(f"[StableHorde] Dilewati: {e}")

    # Tier 4: Kanvas Pemandangan Atmosferik Offline
    print("[Gambar] Menggunakan kanvas pemandangan atmosferik offline.")
    draw_illustrated_fallback_scene(output_path, seed)
    return False


# ==========================================
# 5. MESIN ANIMASI HIDUP (DUAL-POSE + MESH WIND + AUDIO-REACTIVE)
# ==========================================
def verify_video_not_black(video_path):
    try:
        if not os.path.exists(video_path) or os.path.getsize(video_path) < 10000:
            return False
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 10:
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
        ret, frame = cap.read()
        cap.release()
        return bool(ret and frame is not None and frame.mean() > 15.0)
    except Exception:
        return False


def try_free_hf_i2v(image_path, motion_prompt, video_out_path):
    if not HF_KEYS:
        return False

    with open(image_path, "rb") as f:
        img_bytes = f.read()

    for idx, key in enumerate(HF_KEYS):
        client = InferenceClient(token=key)
        for model_id in ["Lightricks/LTX-Video", "Wan-AI/Wan2.1-I2V-14B-480P"]:
            try:
                vid_bytes = client.image_to_video(
                    img_bytes,
                    prompt=f"{motion_prompt}, expressive character animation, fluid motion, 60fps",
                    model=model_id,
                )
                if vid_bytes and len(vid_bytes) > 15000:
                    with open(video_out_path, "wb") as vf:
                        vf.write(vid_bytes)
                    if verify_video_not_black(video_out_path):
                        print(f"[Animasi] Berhasil via HF I2V ({model_id})")
                        return True
            except Exception as e:
                print(f"[HF-I2V] {model_id} Key #{idx + 1} dilewati: {e}")
    return False


def build_vignette_mask(width, height):
    kernel_x = cv2.getGaussianKernel(width, width * 0.68)
    kernel_y = cv2.getGaussianKernel(height, height * 0.68)
    kernel = kernel_y * kernel_x.T
    mask = kernel / kernel.max()
    mask = 0.78 + 0.22 * mask
    return mask[..., None].astype(np.float32)


def build_godrays_overlay(width, height):
    """Membuat berkas cahaya sinematik diagonal lembut."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    angle = (xx * 0.75 + yy * 0.45) / (width * 0.14)
    rays = 0.5 + 0.5 * np.sin(angle) * np.cos(angle * 0.5)
    fade = np.clip(1.0 - (yy / (height * 0.85)), 0.0, 1.0) * np.clip(1.0 - (xx / (width * 1.1)), 0.0, 1.0)
    intensity = (rays ** 2) * fade * 28.0
    overlay = np.zeros((height, width, 3), dtype=np.float32)
    overlay[..., 0] = intensity * 0.75
    overlay[..., 1] = intensity * 0.92
    overlay[..., 2] = intensity * 1.00
    return overlay


def extract_fg_and_clean_bg(img_bgr):
    proxy_w = 240
    proxy_h = int(HEIGHT * (proxy_w / WIDTH))
    small_bgr = cv2.resize(img_bgr, (proxy_w, proxy_h))
    mask_small = np.zeros((proxy_h, proxy_w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (int(proxy_w * 0.14), int(proxy_h * 0.10), int(proxy_w * 0.72), int(proxy_h * 0.80))

    try:
        cv2.grabCut(small_bgr, mask_small, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_small = np.where((mask_small == 2) | (mask_small == 0), 0, 1).astype(np.uint8)
        fg_ratio = fg_small.mean()
        if fg_ratio < 0.05 or fg_ratio > 0.86:
            raise ValueError("Mask ratio out of bounds")
        fg_mask = cv2.resize(fg_small, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    except Exception:
        yy, xx = np.ogrid[:HEIGHT, :WIDTH]
        dist = ((xx - WIDTH / 2) / (WIDTH * 0.36)) ** 2 + ((yy - HEIGHT / 2) / (HEIGHT * 0.36)) ** 2
        fg_mask = (dist <= 1.0).astype(np.uint8)

    alpha = cv2.GaussianBlur(fg_mask.astype(np.float32), (35, 35), 0)[..., None]
    half_w, half_h = WIDTH // 2, HEIGHT // 2
    inpaint_half = cv2.dilate(
        cv2.resize((fg_mask > 0.3).astype(np.uint8), (half_w, half_h)),
        np.ones((9, 9), np.uint8),
        iterations=1,
    )
    bg_half = cv2.inpaint(cv2.resize(img_bgr, (half_w, half_h)), inpaint_half, 5, cv2.INPAINT_TELEA)
    bg_clean = cv2.resize(bg_half, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    return alpha, bg_clean


def apply_organic_wind_mesh(img_bgr, base_x, base_y, phase, amp_x=4.5, amp_y=2.5):
    """Menerapkan gelombang angin & napas organik pada rambut, pakaian, dan dedaunan via cv2.remap."""
    wave_x = amp_x * np.sin(base_y * 0.012 + phase) * np.sin(base_x * 0.006 + phase * 0.7)
    wave_y = amp_y * np.cos(base_x * 0.010 + phase * 0.9)
    map_x = (base_x + wave_x).astype(np.float32)
    map_y = (base_y + wave_y).astype(np.float32)
    return cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def render_living_anime_scene(img_a_path, img_b_path, audio_path, video_out_path, duration, seed, scene_idx=0):
    """
    Merender animasi hidup berlapis:
    - Dual-pose morphing (Pose A -> Pose B)
    - Simulasi angin & napas organik (cv2.remap)
    - Gerakan sinkron suara narator (audio-reactive)
    - Kamera sinematik 6-mode + god-rays + bokeh 2 lapis
    """
    fps = 24
    total_frames = max(int(round(duration * fps)) + 4, 30)
    audio_env = extract_audio_envelope(audio_path, total_frames)

    def load_enhanced(p):
        im = cv2.imread(p)
        if im is None:
            draw_illustrated_fallback_scene(p, seed)
            im = cv2.imread(p)
        im = cv2.resize(im, (WIDTH, HEIGHT))
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * 1.05, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    img_a = load_enhanced(img_a_path)
    alpha_a, bg_a = extract_fg_and_clean_bg(img_a)

    has_pose_b = bool(img_b_path and os.path.exists(img_b_path))
    if has_pose_b:
        img_b = load_enhanced(img_b_path)
        alpha_b, bg_b = extract_fg_and_clean_bg(img_b)
    else:
        img_b, alpha_b, bg_b = img_a, alpha_a, bg_a

    base_y, base_x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    vignette = build_vignette_mask(WIDTH, HEIGHT)
    godrays = build_godrays_overlay(WIDTH, HEIGHT)

    rng = random.Random(seed)
    far_particles = [
        {
            "x": rng.uniform(0, WIDTH),
            "y": rng.uniform(0, HEIGHT),
            "vx": rng.uniform(-0.8, 0.8),
            "vy": rng.uniform(-1.6, -0.4),
            "r": rng.randint(2, 4),
            "phase": rng.uniform(0, 6.28),
        }
        for _ in range(28)
    ]
    near_bokeh = [
        {
            "x": rng.uniform(0, WIDTH),
            "y": rng.uniform(0, HEIGHT),
            "vx": rng.uniform(-2.2, 2.2),
            "vy": rng.uniform(-3.8, -1.2),
            "r": rng.randint(6, 13),
            "phase": rng.uniform(0, 6.28),
        }
        for _ in range(14)
    ]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_out_path, fourcc, fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter gagal dibuka.")

    cam_mode = scene_idx % 6

    for f in range(total_frames):
        progress = f / total_frames
        ease = 0.5 - 0.5 * math.cos(progress * math.pi)
        voice_energy = float(audio_env[f]) if f < len(audio_env) else 0.0

        # Transisi halus antar Pose A dan Pose B
        if has_pose_b:
            morph_t = np.clip((progress - 0.18) / 0.64, 0.0, 1.0)
            morph_ease = morph_t * morph_t * (3.0 - 2.0 * morph_t)
            cur_fg = cv2.addWeighted(img_a, 1.0 - morph_ease, img_b, morph_ease, 0)
            cur_bg = cv2.addWeighted(bg_a, 1.0 - morph_ease, bg_b, morph_ease, 0)
            cur_alpha = alpha_a * (1.0 - morph_ease) + alpha_b * morph_ease
        else:
            cur_fg, cur_bg, cur_alpha = img_a, bg_a, alpha_a

        # Simulasi angin & napas organik pada latar & karakter
        wind_phase = f * 0.14
        bg_waved = apply_organic_wind_mesh(cur_bg, base_x, base_y, wind_phase * 0.7, amp_x=3.5, amp_y=2.0)
        fg_waved = apply_organic_wind_mesh(cur_fg, base_x, base_y, wind_phase * 1.3, amp_x=5.5, amp_y=3.2)

        # 6 Variasi Gerakan Kamera Sinematik
        if cam_mode == 0:  # Dramatic Push-In
            bg_scale = 1.05 + 0.16 * ease
            bg_dx = 28 * (ease - 0.5)
            bg_dy = -22 * ease
        elif cam_mode == 1:  # Left-to-Right Cinematic Pan
            bg_scale = 1.15 + 0.05 * ease
            bg_dx = -48 + 96 * ease
            bg_dy = 12 * math.sin(progress * math.pi)
        elif cam_mode == 2:  # Hero Tilt-Up Reveal
            bg_scale = 1.18 - 0.10 * ease
            bg_dx = 15 * math.sin(progress * math.pi)
            bg_dy = 45 - 90 * ease
        elif cam_mode == 3:  # Right-to-Left Dynamic Pan
            bg_scale = 1.15 + 0.05 * ease
            bg_dx = 48 - 96 * ease
            bg_dy = -12 * math.sin(progress * math.pi)
        elif cam_mode == 4:  # Pull-Out Epic Reveal
            bg_scale = 1.22 - 0.16 * ease
            bg_dx = -26 * (ease - 0.5)
            bg_dy = 20 * ease
        else:  # Action Orbit Drift
            bg_scale = 1.12 + 0.08 * math.sin(progress * math.pi)
            bg_dx = 36 * math.sin(progress * 1.5 * math.pi)
            bg_dy = 24 * math.cos(progress * 1.5 * math.pi) - 12

        M_bg = np.float32([
            [bg_scale, 0, (WIDTH * (1 - bg_scale)) / 2 + bg_dx],
            [0, bg_scale, (HEIGHT * (1 - bg_scale)) / 2 + bg_dy],
        ])
        frame_bg = cv2.warpAffine(bg_waved, M_bg, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT_101)

        # Gerak karakter depan (1.8x parallax + ayunan napas + reaksi suara narator)
        fg_scale = bg_scale * (1.03 + 0.05 * ease + 0.015 * voice_energy)
        fg_dx = -bg_dx * 1.55 + 6.0 * math.sin(progress * 4.0 * math.pi)
        fg_dy = -bg_dy * 1.25 + 12.0 * math.sin(progress * 5.0 * math.pi) - (9.0 * voice_energy)
        angle_deg = 2.1 * math.sin(progress * 3.0 * math.pi) + (1.2 * voice_energy * math.sin(f * 0.6))

        M_fg = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), angle_deg, fg_scale)
        M_fg[0, 2] += fg_dx
        M_fg[1, 2] += fg_dy

        frame_fg = cv2.warpAffine(fg_waved, M_fg, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT_101)
        alpha_warped = cv2.warpAffine(cur_alpha, M_fg, (WIDTH, HEIGHT))[..., None]

        composed = frame_fg * alpha_warped + frame_bg * (1.0 - alpha_warped)

        # Tambahkan berkas cahaya sinematik berdenyut halus
        ray_pulse = 0.75 + 0.25 * math.sin(f * 0.12) + 0.20 * voice_energy
        composed = np.clip(composed * vignette + godrays * ray_pulse, 0, 255).astype(np.uint8)

        # Partikel cahaya 2 lapis (kedalaman 3D)
        overlay = composed.copy()
        for p in far_particles:
            px = int((p["x"] + p["vx"] * f) % WIDTH)
            py = int((p["y"] + p["vy"] * f) % HEIGHT)
            glow = 0.5 + 0.5 * math.sin(p["phase"] + f * 0.22)
            if glow > 0.35:
                cv2.circle(overlay, (px, py), p["r"], (210, 240, 255), -1, lineType=cv2.LINE_AA)

        for b in near_bokeh:
            bx = int((b["x"] + b["vx"] * f) % WIDTH)
            by = int((b["y"] + b["vy"] * f) % HEIGHT)
            glow = 0.5 + 0.5 * math.sin(b["phase"] + f * 0.18)
            if glow > 0.25:
                cv2.circle(overlay, (bx, by), b["r"], (175, 230, 255), -1, lineType=cv2.LINE_AA)
                cv2.circle(overlay, (bx, by), max(2, b["r"] // 2), (255, 255, 255), -1, lineType=cv2.LINE_AA)

        composed = cv2.addWeighted(overlay, 0.42, composed, 0.58, 0)
        writer.write(composed)

    writer.release()

    if not verify_video_not_black(video_out_path):
        raise RuntimeError(f"Verifikasi video gagal: {video_out_path}")


# ==========================================
# 6. MUSIK LATAR MULTI-MOOD + AUTO-DUCKING
# ==========================================
def generate_cinematic_bgm(wav_path, total_duration, speech_intervals, mood="warm"):
    sample_rate = 44100
    n_samples = int(total_duration * sample_rate)
    t = np.linspace(0, total_duration, n_samples, endpoint=False)

    mood_chords = {
        "warm": [
            [130.81, 196.00, 246.94, 329.63],
            [110.00, 164.81, 196.00, 261.63],
            [87.31, 130.81, 174.61, 220.00],
            [98.00, 146.83, 196.00, 246.94],
        ],
        "emotional": [
            [110.00, 164.81, 220.00, 261.63],
            [87.31, 130.81, 174.61, 220.00],
            [130.81, 196.00, 261.63, 329.63],
            [98.00, 146.83, 196.00, 246.94],
        ],
        "epic": [
            [73.42, 146.83, 220.00, 293.66],
            [58.27, 116.54, 174.61, 233.08],
            [65.41, 130.81, 196.00, 261.63],
            [73.42, 146.83, 220.00, 329.63],
        ],
    }
    chords = mood_chords.get(mood, mood_chords["warm"])
    chord_dur = 3.5 if mood == "epic" else 4.2
    signal = np.zeros(n_samples, dtype=np.float32)

    for i in range(int(math.ceil(total_duration / chord_dur))):
        start_idx = int(i * chord_dur * sample_rate)
        end_idx = min(int((i + 1) * chord_dur * sample_rate), n_samples)
        seg_t = t[start_idx:end_idx] - (i * chord_dur)
        seg_len = end_idx - start_idx
        if seg_len <= 0:
            continue

        env = np.minimum(seg_t / 0.8, 1.0) * np.minimum((chord_dur - seg_t) / 0.8, 1.0)
        env = np.clip(env, 0.0, 1.0)

        chord = chords[i % len(chords)]
        pad = np.zeros(seg_len, dtype=np.float32)
        for freq in chord:
            pad += 0.22 * np.sin(2 * np.pi * freq * seg_t)
            pad += 0.06 * np.sin(2 * np.pi * (freq * 2.0) * seg_t)
        signal[start_idx:end_idx] += pad * env

    gain = np.full(n_samples, 0.26, dtype=np.float32)
    for (s_start, s_end) in speech_intervals:
        idx0 = max(0, int(s_start * sample_rate))
        idx1 = min(n_samples, int(s_end * sample_rate))
        gain[idx0:idx1] = 0.10

    kernel_size = int(sample_rate * 0.25)
    gain = np.convolve(gain, np.ones(kernel_size) / kernel_size, mode="same")

    fade_in = min(int(1.2 * sample_rate), n_samples)
    fade_out = min(int(1.5 * sample_rate), n_samples)
    gain[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    gain[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    final_audio = np.clip(signal * gain * 32767, -32767, 32767).astype(np.int16)
    with wave.open(wav_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(final_audio.tobytes())


# ==========================================
# 7. SUBTITLE ASS RINGKAS DI BAWAH LAYAR
# ==========================================
def sanitize_subtitle_text(text):
    clean = re.sub(r"[<>{}\[\]\\]", "", text)
    return re.sub(r"\s+", " ", clean).strip()


def format_ass_time(seconds):
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        secs += 1
        cs = 0
    return f"{hrs}:{mins:02}:{secs:02}.{cs:02}"


def build_chunked_ass_events(narration, start_time, speech_dur, words_per_chunk=4, wrap_chars=26):
    words = narration.split()
    if not words:
        return []
    chunks = [" ".join(words[i : i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]
    total_chars = sum(max(1, len(c)) for c in chunks)
    events = []
    cursor = start_time

    for idx, chunk in enumerate(chunks):
        portion = max(1, len(chunk)) / total_chars
        dur = speech_dur * portion
        end_t = (start_time + speech_dur + 0.10) if idx == len(chunks) - 1 else (cursor + dur)
        wrapped = "\\N".join(textwrap.wrap(chunk, width=wrap_chars))
        events.append(f"Dialogue: 0,{format_ass_time(cursor)},{format_ass_time(end_t)},Default,,0,0,0,,{wrapped}")
        cursor += dur
    return events


def write_ass_subtitle_file(ass_path, events):
    font_size = 32 if ASPECT_RATIO == "9:16" else 36
    margin_v = 65 if ASPECT_RATIO == "9:16" else 45
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 1

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H99000000,1,0,0,0,100,100,0,0,3,7,0,2,45,45,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events) + "\n")


# ==========================================
# 8. PIPELINE UTAMA
# ==========================================
def main():
    print("=== MEMULAI STUDIO ANIMASI AI PRO (LIVING ANIME ENGINE) ===")
    story = generate_storyboard()
    char_sheet = story.get("character_sheet", "")
    scenes = story.get("scenes", [])

    clips = []
    opened_resources = []
    ass_events = []
    speech_intervals = []
    current_time = 0.0
    crossfade_dur = 0.25
    base_seed = int(time.time()) % 100000
    wrap_chars = 26 if ASPECT_RATIO == "9:16" else 46
    shot_angles = ["medium shot", "wide cinematic shot", "close-up expressive shot", "dramatic angle shot"]

    for idx, scene in enumerate(scenes):
        print(f"\n--- Adegan {idx + 1}/{len(scenes)} ---")
        audio_file = os.path.join(OUTPUT_DIR, f"voice_{idx}.mp3")
        img_file_a = os.path.join(OUTPUT_DIR, f"frame_{idx}_a.jpg")
        img_file_b = os.path.join(OUTPUT_DIR, f"frame_{idx}_b.jpg")
        scene_vid = os.path.join(OUTPUT_DIR, f"scene_{idx}.mp4")

        narration = sanitize_subtitle_text(scene["narration"])
        motion_prompt = scene.get("motion_prompt", "Character moves naturally, cinematic animation")
        visual_start = scene["visual_prompt"]
        visual_end = scene.get("visual_prompt_end", f"{visual_start}, expressive dynamic pose, subtle movement")
        shot = shot_angles[idx % len(shot_angles)]

        # 1. Dubbing Suara Indonesia
        generate_guaranteed_tts(narration, audio_file)
        audio_clip = AudioFileClip(audio_file)
        speech_dur = audio_clip.duration
        target_dur = speech_dur + 0.55

        # 2. Render Pose A (Awal) & Pose B (Lanjutan)
        scene_seed = base_seed + idx * 7
        prompt_a = f"{STYLE}, {shot}, {char_sheet}, {visual_start}, bright vibrant colors, cinematic lighting"
        t0 = time.time()
        ok_a = generate_guaranteed_image(prompt_a, img_file_a, seed=scene_seed)
        elapsed_a = time.time() - t0

        has_b = False
        if ok_a and elapsed_a < 22.0:
            prompt_b = f"{STYLE}, {shot}, {char_sheet}, {visual_end}, bright vibrant colors, cinematic lighting"
            has_b = generate_guaranteed_image(prompt_b, img_file_b, seed=scene_seed)

        # 3. Render Gerak Animasi Hidup
        used_hf = try_free_hf_i2v(img_file_a, motion_prompt, scene_vid)
        if not used_hf:
            render_living_anime_scene(
                img_file_a,
                img_file_b if has_b else None,
                audio_file,
                scene_vid,
                target_dur,
                seed=scene_seed,
                scene_idx=idx,
            )

        raw_v = VideoFileClip(scene_vid).without_audio().set_fps(24).resize((WIDTH, HEIGHT))
        vid_clip = raw_v.subclip(0, min(target_dur, raw_v.duration))
        if vid_clip.duration < target_dur:
            vid_clip = vid_clip.fx(vfx.loop, duration=target_dur)

        if idx == 0:
            vid_clip = vid_clip.fx(vfx.fadein, 0.35)
        else:
            vid_clip = vid_clip.fx(vfx.crossfadein, crossfade_dur)

        if idx == len(scenes) - 1:
            vid_clip = vid_clip.fx(vfx.fadeout, 0.45)

        vid_clip = vid_clip.set_audio(audio_clip)
        clips.append(vid_clip)
        opened_resources.extend([audio_clip, raw_v, vid_clip])

        speech_intervals.append((current_time, current_time + speech_dur))
        ass_events.extend(
            build_chunked_ass_events(narration, current_time, speech_dur, words_per_chunk=4, wrap_chars=wrap_chars)
        )
        current_time += (target_dur - crossfade_dur) if idx < len(scenes) - 1 else target_dur

    raw_video = os.path.join(OUTPUT_DIR, "raw_animasi.mp4")
    bgm_wav = os.path.join(OUTPUT_DIR, "bgm_cinematic.wav")
    ass_path = os.path.join(OUTPUT_DIR, "subtitles.ass")
    final_video = os.path.join(OUTPUT_DIR, "animasi_final.mp4")

    write_ass_subtitle_file(ass_path, ass_events)

    print("\nMenggabungkan adegan dengan transisi cross-fade...")
    final_clip = concatenate_videoclips(clips, method="compose", padding=-crossfade_dur)
    total_dur = final_clip.duration
    final_clip.write_videofile(
        raw_video,
        fps=24,
        codec="libx264",
        audio_codec="aac",
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    )
    final_clip.close()
    for res_obj in opened_resources:
        try:
            res_obj.close()
        except Exception:
            pass

    print("Mixing audio 44.1kHz & membakar subtitle ringkas di bawah layar...")
    if BGM_MOOD != "none":
        generate_cinematic_bgm(bgm_wav, total_dur, speech_intervals, mood=BGM_MOOD)
        filter_complex = (
            f"[0:v]ass={ass_path}[vout];"
            "[0:a]aresample=44100,volume=1.15[va];"
            "[1:a]aresample=44100[ba];"
            "[va][ba]amix=inputs=2:duration=first:normalize=0[aout]"
        )
        cmd = [
            "ffmpeg", "-y", "-i", raw_video, "-i", bgm_wav,
            "-filter_complex", filter_complex,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "21",
            "-c:a", "aac", "-b:a", "160k",
            final_video,
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-i", raw_video,
            "-vf", f"ass={ass_path}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "21",
            "-c:a", "aac", "-b:a", "160k",
            final_video,
        ]

    subprocess.run(cmd, check=True)

    if not verify_video_not_black(final_video):
        raise RuntimeError("Pengecekan akhir gagal: video final tidak valid.")

    print(f"SELESAI! Video MP4 siap putar: {final_video}")


if __name__ == "__main__":
    main()
