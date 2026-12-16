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
# 1. STORYBOARD 5-LAPIS (ANTI-LIMIT TOTAL)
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
    """Cadangan tingkat akhir tanpa API key sama sekali agar pipeline 0% gagal."""
    clean_topic = re.sub(r"\s+", " ", topic).strip()
    templates = [
        {
            "narration": f"Kisah bermula tentang {clean_topic}, sebuah perjalanan penuh keajaiban.",
            "visual_prompt": f"standing at the beginning of a scenic path looking ahead with wonder, theme: {clean_topic}",
            "motion_prompt": "Character looks around curiously as gentle breeze blows, smooth camera push in",
        },
        {
            "narration": "Langkah demi langkah dilewati meski tantangan mulai muncul di depan mata.",
            "visual_prompt": f"walking bravely through a dramatic glowing environment, theme: {clean_topic}",
            "motion_prompt": "Character moves forward steadily with determined expression, cinematic parallax",
        },
        {
            "narration": "Sebuah cahaya harapan akhirnya menyinari jalan menuju jawaban yang dicari.",
            "visual_prompt": f"discovering a radiant magical light burst in the center of the scene, theme: {clean_topic}",
            "motion_prompt": "Glowing light particles rise around character, expressive reaction",
        },
        {
            "narration": "Dari perjalanan ini, tersimpan pelajaran berharga yang tak akan terlupakan.",
            "visual_prompt": f"smiling peacefully under a golden sky looking toward the horizon, theme: {clean_topic}",
            "motion_prompt": "Character smiles warmly while clouds drift slowly in the background",
        },
    ]
    scenes = [templates[i % len(templates)] for i in range(count)]
    return {
        "title": clean_topic[:60],
        "character_sheet": "A charming young adventurer with expressive eyes, detailed outfit, warm cinematic rim lighting",
        "scenes": scenes,
    }


def generate_storyboard():
    # Jalur 0: Storyboard Manual dari Mode Sutradara Web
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
        "   - 'narration': narasi bahasa Indonesia yang emosional dan alami, maksimal 16 kata.\n"
        "   - 'visual_prompt': deskripsi bahasa Inggris adegan (karakter di tengah frame, ekspresi, latar detail) tanpa mengulang style.\n"
        "   - 'motion_prompt': deskripsi bahasa Inggris gerakan karakter & kamera.\n"
        "Format JSON:\n"
        '{"title": "...", "character_sheet": "...", "scenes": [{"narration": "...", "visual_prompt": "...", "motion_prompt": "..."}]}'
    )
    user_prompt = f"Buat cerita animasi yang menyentuh dan menarik tentang: {TOPIC}"

    # Jalur 1: Groq Multi-Key & Multi-Model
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
                        "temperature": 0.7,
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

    # Jalur 2: Google Gemini Multi-Key & Multi-Model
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
                        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7},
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

    # Jalur 3: Hugging Face Serverless Text (Jika HF_TOKEN ada)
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
                    max_tokens=1200,
                )
                data = extract_json_object(out.choices[0].message.content)
                if data.get("scenes"):
                    print(f"[Naskah] Berhasil via HuggingFace ({hf_llm})")
                    return data
            except Exception as e:
                print(f"[HF-LLM] {hf_llm} Key #{idx + 1} dilewati: {e}")

    # Jalur 4: Pollinations Free Text Endpoint (Tanpa API Key)
    try:
        print("[Naskah] Mencoba jalur gratis Pollinations Text...")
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
            timeout=50,
        )
        if res.status_code == 200:
            data = extract_json_object(res.json()["choices"][0]["message"]["content"])
            if data.get("scenes"):
                print("[Naskah] Berhasil via Pollinations Free LLM")
                return data
    except Exception as e:
        print(f"[Pollinations-LLM] Dilewati: {e}")

    # Jalur 5: Offline Story Engine (Jaminan 0% Gagal saat Semua API Limit)
    print("[Naskah] Semua API sedang penuh/limit, beralih ke Offline Story Engine...")
    return build_offline_fallback_storyboard(TOPIC, SCENE_COUNT)


# ==========================================
# 2. DUBBING SUARA INDONESIA (DUAL ENGINE)
# ==========================================
async def _edge_tts_save(text, voice_name, output_path):
    communicate = edge_tts.Communicate(text, voice_name, rate="+3%")
    await communicate.save(output_path)


def generate_guaranteed_tts(text, output_path):
    voices_to_try = [VOICE, "id-ID-GadisNeural" if VOICE != "id-ID-GadisNeural" else "id-ID-ArdiNeural"]

    # Jalur 1: Microsoft Edge Neural TTS (Retry 3x)
    for v in voices_to_try:
        for attempt in range(2):
            try:
                asyncio.run(_edge_tts_save(text, v, output_path))
                if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
                    return
            except Exception as e:
                print(f"[Edge-TTS] {v} percobaan {attempt + 1} gagal: {e}")
                time.sleep(1.5)

    # Jalur 2: Google TTS (gTTS) sebagai cadangan bebas limit
    try:
        print("[TTS] Beralih ke Google TTS (gTTS) fallback...")
        tts = gTTS(text=text, lang="id", slow=False)
        tts.save(output_path)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
            return
    except Exception as e:
        print(f"[gTTS] Gagal: {e}")

    # Jalur 3: Audio senyap berdurasi sesuai panjang teks agar pipeline tidak pernah crash
    est_dur = max(2.5, len(text.split()) * 0.45)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", str(est_dur), output_path],
        check=True,
    )


# ==========================================
# 3. VALIDASI KETAT ANTI-HITAM & ANTI-BANNER
# ==========================================
def save_if_valid_image(raw_bytes, output_path, expect_exact_size=False):
    """Menolak file corrupt, layar hitam, banner error putih, maupun ukuran banner limit."""
    try:
        if not raw_bytes or len(raw_bytes) < 7000:
            return False
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

        # Jika endpoint mendukung dimensi custom (Pollinations), tolak gambar yang dimensinya meleset
        # (indikasi kuat gambar statis Rate Limit / Queue Full)
        if expect_exact_size and img.size != (WIDTH, HEIGHT):
            print(f"[Validasi] Ditolak (dimensi {img.size} != {(WIDTH, HEIGHT)}, indikasi banner limit)")
            return False

        arr = np.array(img, dtype=np.float32)
        mean_brightness = arr.mean()
        std_contrast = arr.std()
        pure_black_ratio = np.mean(arr < 10.0)
        pure_white_ratio = np.mean(arr > 246.0)

        if mean_brightness < 16.0 or std_contrast < 13.0:
            print(f"[Validasi] Ditolak (terlalu gelap/polos: mean={mean_brightness:.1f}, std={std_contrast:.1f})")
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
    """
    Kanvas ilustrasi 2D multi-layer (langit senja/malam, bulan/matahari bersinar,
    pegunungan berlapis, bintang, & siluet karakter utama) sehingga 0% layar hitam/kosong.
    """
    rng = random.Random(seed)
    themes = [
        {"sky_top": (18, 32, 78), "sky_bot": (88, 128, 218), "hill1": (26, 48, 96), "hill2": (15, 28, 62), "orb": (255, 245, 200)},
        {"sky_top": (68, 24, 92), "sky_bot": (236, 128, 108), "hill1": (74, 32, 86), "hill2": (42, 18, 54), "orb": (255, 224, 150)},
        {"sky_top": (14, 62, 68), "sky_bot": (78, 186, 162), "hill1": (18, 78, 76), "hill2": (10, 46, 48), "orb": (235, 255, 225)},
    ]
    th = rng.choice(themes)
    canvas = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)

    # Gradasi langit
    for y in range(HEIGHT):
        t = y / HEIGHT
        r = int(th["sky_top"][0] * (1 - t) + th["sky_bot"][0] * t)
        g = int(th["sky_top"][1] * (1 - t) + th["sky_bot"][1] * t)
        b = int(th["sky_top"][2] * (1 - t) + th["sky_bot"][2] * t)
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

    # Bintang / kunang-kunang
    for _ in range(45):
        sx, sy = rng.randint(20, WIDTH - 20), rng.randint(20, int(HEIGHT * 0.65))
        sr = rng.randint(1, 3)
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 252, 230))

    # Bulan / Matahari bercahaya di belakang karakter
    ox, oy = WIDTH // 2, int(HEIGHT * 0.36)
    orb_r = int(min(WIDTH, HEIGHT) * 0.14)
    draw.ellipse([ox - orb_r, oy - orb_r, ox + orb_r, oy + orb_r], fill=th["orb"])

    # Bukit latar belakang & depan
    draw.ellipse([-WIDTH * 0.3, int(HEIGHT * 0.62), WIDTH * 0.9, int(HEIGHT * 1.15)], fill=th["hill1"])
    draw.ellipse([WIDTH * 0.1, int(HEIGHT * 0.66), WIDTH * 1.3, int(HEIGHT * 1.20)], fill=th["hill2"])

    # Siluet karakter utama di tengah agar GrabCut & Parallax tetap hidup
    cx, cy = WIDTH // 2, int(HEIGHT * 0.56)
    head_r = int(min(WIDTH, HEIGHT) * 0.055)
    char_col = (24, 28, 46)
    draw.ellipse([cx - head_r, cy - head_r * 2, cx + head_r, cy], fill=char_col)
    draw.rounded_rectangle(
        [cx - int(head_r * 1.2), cy, cx + int(head_r * 1.2), cy + int(head_r * 2.8)],
        radius=18,
        fill=char_col,
    )

    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=1.2))
    canvas.save(output_path, format="JPEG", quality=94)


def generate_guaranteed_image(prompt, output_path, seed):
    encoded = urllib.parse.quote(prompt)

    # Tier 1: Pollinations AI (flux lalu turbo) dengan validasi dimensi ketat
    for model in ["flux", "turbo"]:
        for attempt in range(2):
            try:
                url = (
                    f"https://image.pollinations.ai/prompt/{encoded}"
                    f"?width={WIDTH}&height={HEIGHT}&seed={seed + attempt * 11}&nologo=true&model={model}"
                )
                r = requests.get(url, headers=HEADERS_BROWSER, timeout=70)
                ctype = r.headers.get("Content-Type", "")
                if r.status_code == 200 and "image" in ctype:
                    if save_if_valid_image(r.content, output_path, expect_exact_size=True):
                        print(f"[Gambar] Berhasil via Pollinations ({model})")
                        return
            except Exception as e:
                print(f"[Pollinations-{model}] Percobaan {attempt + 1} gagal: {e}")
            time.sleep(2)

    # Tier 2: Hugging Face Free Serverless
    for idx, key in enumerate(HF_KEYS):
        for hf_model in ["black-forest-labs/FLUX.1-schnell", "stabilityai/stable-diffusion-xl-base-1.0"]:
            try:
                client = InferenceClient(token=key)
                pil_img = client.text_to_image(prompt, model=hf_model)
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                if save_if_valid_image(buf.getvalue(), output_path, expect_exact_size=False):
                    print(f"[Gambar] Berhasil via HuggingFace ({hf_model})")
                    return
            except Exception as e:
                print(f"[HF-T2I] Key #{idx + 1} ({hf_model}) dilewati: {e}")

    # Tier 3: Stable Horde Anonymous Grid (100% Gratis Tanpa Akun)
    try:
        print("[Gambar] Mencoba Stable Horde Free Grid...")
        sh_w, sh_h = (512, 896) if ASPECT_RATIO == "9:16" else (896, 512)
        sh_headers = {"apikey": "0000000000", "Client-Agent": "AnimasiStudioPro:4.0:github"}
        submit = requests.post(
            "https://stablehorde.net/api/v2/generate/async",
            headers=sh_headers,
            json={
                "prompt": prompt,
                "params": {"width": sh_w, "height": sh_h, "steps": 22, "n": 1},
                "nsfw": False,
                "censor_nsfw": True,
            },
            timeout=25,
        )
        if submit.status_code in (200, 202):
            job_id = submit.json()["id"]
            for _ in range(25):
                time.sleep(4)
                chk = requests.get(f"https://stablehorde.net/api/v2/generate/check/{job_id}", timeout=20).json()
                if chk.get("done"):
                    st = requests.get(f"https://stablehorde.net/api/v2/generate/status/{job_id}", timeout=20).json()
                    img_data = st["generations"][0]["img"]
                    raw = requests.get(img_data, timeout=30).content if img_data.startswith("http") else base64.b64decode(img_data)
                    if save_if_valid_image(raw, output_path, expect_exact_size=False):
                        print("[Gambar] Berhasil via Stable Horde Free Grid!")
                        return
                    break
    except Exception as e:
        print(f"[StableHorde] Dilewati: {e}")

    # Tier 4: Ilustrasi 2D Multi-Layer Offline (Jaminan 0% Layar Hitam)
    print("[Gambar] Menggunakan ilustrasi 2D multi-layer offline sebagai cadangan akhir.")
    draw_illustrated_fallback_scene(output_path, seed)


# ==========================================
# 5. ANIMATOR 2.5D PARALLAX + VERIFIKASI FRAME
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
                    prompt=f"{motion_prompt}, fluid animation, vibrant colors",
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
    kernel_x = cv2.getGaussianKernel(width, width * 0.65)
    kernel_y = cv2.getGaussianKernel(height, height * 0.65)
    kernel = kernel_y * kernel_x.T
    mask = kernel / kernel.max()
    mask = 0.74 + 0.26 * mask
    return mask[..., None].astype(np.float32)


def render_premium_25d_animation(image_path, video_out_path, duration, seed):
    fps = 24
    total_frames = max(int(round(duration * fps)) + 4, 30)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        draw_illustrated_fallback_scene(image_path, seed)
        img_bgr = cv2.imread(image_path)
    img_bgr = cv2.resize(img_bgr, (WIDTH, HEIGHT))

    # Tingkatkan vibrance warna
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.12, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * 1.04, 0, 255)
    img_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # GrabCut cepat pada proxy 240px
    proxy_w = 240
    proxy_h = int(HEIGHT * (proxy_w / WIDTH))
    small_bgr = cv2.resize(img_bgr, (proxy_w, proxy_h))
    mask_small = np.zeros((proxy_h, proxy_w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (int(proxy_w * 0.15), int(proxy_h * 0.12), int(proxy_w * 0.70), int(proxy_h * 0.78))

    try:
        cv2.grabCut(small_bgr, mask_small, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_small = np.where((mask_small == 2) | (mask_small == 0), 0, 1).astype(np.uint8)
        fg_ratio = fg_small.mean()
        if fg_ratio < 0.05 or fg_ratio > 0.85:
            raise ValueError("Mask ratio out of bounds")
        fg_mask = cv2.resize(fg_small, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    except Exception:
        yy, xx = np.ogrid[:HEIGHT, :WIDTH]
        dist = ((xx - WIDTH / 2) / (WIDTH * 0.35)) ** 2 + ((yy - HEIGHT / 2) / (HEIGHT * 0.35)) ** 2
        fg_mask = (dist <= 1.0).astype(np.uint8)

    alpha = cv2.GaussianBlur(fg_mask.astype(np.float32), (35, 35), 0)[..., None]

    # Inpaint latar belakang pada skala setengah agar halus & super cepat
    half_w, half_h = WIDTH // 2, HEIGHT // 2
    inpaint_half = cv2.dilate(
        cv2.resize((fg_mask > 0.3).astype(np.uint8), (half_w, half_h)),
        np.ones((9, 9), np.uint8),
        iterations=1,
    )
    bg_half = cv2.inpaint(cv2.resize(img_bgr, (half_w, half_h)), inpaint_half, 5, cv2.INPAINT_TELEA)
    bg_clean = cv2.resize(bg_half, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    vignette = build_vignette_mask(WIDTH, HEIGHT)

    rng = random.Random(seed)
    particles = [
        {
            "x": rng.uniform(0, WIDTH),
            "y": rng.uniform(0, HEIGHT),
            "vx": rng.uniform(-0.7, 0.7),
            "vy": rng.uniform(-1.5, -0.35),
            "r": rng.randint(2, 5),
            "phase": rng.uniform(0, 6.28),
        }
        for _ in range(30)
    ]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_out_path, fourcc, fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter gagal dibuka.")

    direction = 1 if seed % 2 == 0 else -1

    for f in range(total_frames):
        progress = f / total_frames

        bg_scale = 1.04 + 0.07 * progress
        bg_dx = direction * 16 * math.sin(progress * math.pi)
        M_bg = np.float32([
            [bg_scale, 0, (WIDTH * (1 - bg_scale)) / 2 + bg_dx],
            [0, bg_scale, (HEIGHT * (1 - bg_scale)) / 2],
        ])
        frame_bg = cv2.warpAffine(bg_clean, M_bg, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT_101)

        fg_scale = 1.06 + 0.11 * progress + 0.012 * math.sin(progress * 4 * math.pi)
        fg_dx = -direction * 22 * math.sin(progress * math.pi)
        fg_dy = 7 * math.sin(progress * 3 * math.pi)
        M_fg = np.float32([
            [fg_scale, 0, (WIDTH * (1 - fg_scale)) / 2 + fg_dx],
            [0, fg_scale, (HEIGHT * (1 - fg_scale)) / 2 + fg_dy],
        ])
        frame_fg = cv2.warpAffine(img_bgr, M_fg, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT_101)
        alpha_warped = cv2.warpAffine(alpha, M_fg, (WIDTH, HEIGHT))[..., None]

        composed = frame_fg * alpha_warped + frame_bg * (1.0 - alpha_warped)
        composed = np.clip(composed * vignette, 0, 255).astype(np.uint8)

        overlay = composed.copy()
        for p in particles:
            px = int((p["x"] + p["vx"] * f) % WIDTH)
            py = int((p["y"] + p["vy"] * f) % HEIGHT)
            glow = 0.5 + 0.5 * math.sin(p["phase"] + f * 0.2)
            if glow > 0.35:
                cv2.circle(overlay, (px, py), p["r"], (195, 242, 255), -1, lineType=cv2.LINE_AA)
        composed = cv2.addWeighted(overlay, 0.5, composed, 0.5, 0)

        writer.write(composed)

    writer.release()

    if not verify_video_not_black(video_out_path):
        raise RuntimeError(f"Verifikasi video gagal (terdeteksi hitam/kosong): {video_out_path}")


# ==========================================
# 6. MUSIK LATAR MULTI-MOOD + AUTO-DUCKING
# ==========================================
def generate_cinematic_bgm(wav_path, total_duration, speech_intervals, mood="warm"):
    sample_rate = 44100
    n_samples = int(total_duration * sample_rate)
    t = np.linspace(0, total_duration, n_samples, endpoint=False)

    mood_chords = {
        "warm": [
            [130.81, 196.00, 246.94, 329.63],  # Cmaj7
            [110.00, 164.81, 196.00, 261.63],  # Am7
            [87.31, 130.81, 174.61, 220.00],   # Fmaj7
            [98.00, 146.83, 196.00, 246.94],   # G6
        ],
        "emotional": [
            [110.00, 164.81, 220.00, 261.63],  # Am
            [87.31, 130.81, 174.61, 220.00],   # Fmaj7
            [130.81, 196.00, 261.63, 329.63],  # C
            [98.00, 146.83, 196.00, 246.94],   # G
        ],
        "epic": [
            [73.42, 146.83, 220.00, 293.66],   # Dm
            [58.27, 116.54, 174.61, 233.08],   # Bb
            [65.41, 130.81, 196.00, 261.63],   # C
            [73.42, 146.83, 220.00, 329.63],   # Dm9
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


def sanitize_subtitle_text(text):
    clean = re.sub(r"[<>{}\[\]]", "", text)
    return re.sub(r"\s+", " ", clean).strip()


def format_srt_time(seconds):
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02}:{mins:02}:{secs:02},{millis:03}"


# ==========================================
# 7. PIPELINE UTAMA
# ==========================================
def main():
    print("=== MEMULAI STUDIO ANIMASI AI PRO (ZERO-FAIL EDITION) ===")
    story = generate_storyboard()
    char_sheet = story.get("character_sheet", "")
    scenes = story.get("scenes", [])

    clips = []
    opened_resources = []
    srt_entries = []
    speech_intervals = []
    current_time = 0.0
    base_seed = int(time.time()) % 100000
    wrap_width = 28 if ASPECT_RATIO == "9:16" else 48
    shot_angles = ["medium shot", "wide cinematic shot", "close-up expressive shot", "dramatic angle shot"]

    for idx, scene in enumerate(scenes):
        print(f"\n--- Adegan {idx + 1}/{len(scenes)} ---")
        audio_file = os.path.join(OUTPUT_DIR, f"voice_{idx}.mp3")
        img_file = os.path.join(OUTPUT_DIR, f"frame_{idx}.jpg")
        scene_vid = os.path.join(OUTPUT_DIR, f"scene_{idx}.mp4")

        narration = sanitize_subtitle_text(scene["narration"])
        motion_prompt = scene.get("motion_prompt", "Character moves naturally, cinematic animation")
        shot = shot_angles[idx % len(shot_angles)]

        # 1. Dubbing Suara Indonesia (Dual TTS)
        generate_guaranteed_tts(narration, audio_file)
        audio_clip = AudioFileClip(audio_file)
        speech_dur = audio_clip.duration
        target_dur = speech_dur + 0.45

        # 2. Gambar Awal (4-Tier Gratis + Validasi Non-Hitam & Dimensi)
        full_prompt = f"{STYLE}, {shot}, {char_sheet}, {scene['visual_prompt']}, bright vibrant colors, cinematic lighting"
        generate_guaranteed_image(full_prompt, img_file, seed=base_seed + idx * 3)

        # 3. Animasi Gerak + Verifikasi Frame
        used_hf = try_free_hf_i2v(img_file, motion_prompt, scene_vid)
        if not used_hf:
            render_premium_25d_animation(img_file, scene_vid, target_dur, seed=base_seed + idx)

        raw_v = VideoFileClip(scene_vid).without_audio().set_fps(24).resize((WIDTH, HEIGHT))
        vid_clip = raw_v.subclip(0, min(target_dur, raw_v.duration))
        if vid_clip.duration < target_dur:
            vid_clip = vid_clip.fx(vfx.loop, duration=target_dur)

        if idx == 0:
            vid_clip = vid_clip.fx(vfx.fadein, 0.4)
        if idx == len(scenes) - 1:
            vid_clip = vid_clip.fx(vfx.fadeout, 0.5)

        vid_clip = vid_clip.set_audio(audio_clip)
        clips.append(vid_clip)
        opened_resources.extend([audio_clip, raw_v, vid_clip])

        speech_intervals.append((current_time, current_time + speech_dur))
        wrapped_caption = "\n".join(textwrap.wrap(narration, width=wrap_width))
        start_str = format_srt_time(current_time)
        end_str = format_srt_time(current_time + speech_dur + 0.15)
        srt_entries.append(f"{idx + 1}\n{start_str} --> {end_str}\n{wrapped_caption}\n")
        current_time += target_dur

    raw_video = os.path.join(OUTPUT_DIR, "raw_animasi.mp4")
    bgm_wav = os.path.join(OUTPUT_DIR, "bgm_cinematic.wav")
    srt_path = os.path.join(OUTPUT_DIR, "subtitles.srt")
    final_video = os.path.join(OUTPUT_DIR, "animasi_final.mp4")

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt_entries))

    print("\nMenggabungkan adegan...")
    final_clip = concatenate_videoclips(clips, method="compose")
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

    print("Mixing audio 44.1kHz, burning subtitle & mengunci format yuv420p...")
    font_size = 15 if ASPECT_RATIO == "9:16" else 18
    subtitle_style = (
        f"FontName=DejaVu Sans,Bold=1,FontSize={font_size},PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,BackColour=&H80000000,BorderStyle=3,Outline=2,Shadow=0,MarginV=50"
    )

    if BGM_MOOD != "none":
        generate_cinematic_bgm(bgm_wav, total_dur, speech_intervals, mood=BGM_MOOD)
        filter_complex = (
            f"[0:v]subtitles={srt_path}:force_style='{subtitle_style}'[vout];"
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
            "-vf", f"subtitles={srt_path}:force_style='{subtitle_style}'",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "21",
            "-c:a", "aac", "-b:a", "160k",
            final_video,
        ]

    subprocess.run(cmd, check=True)

    if not verify_video_not_black(final_video):
        raise RuntimeError("Pengecekan akhir gagal: video final tidak valid.")

    print(f"SELESAI 100% VALID! Video MP4 siap putar di semua HP/PC: {final_video}")


if __name__ == "__main__":
    main()
