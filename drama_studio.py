import asyncio
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import textwrap
import time
import numpy as np
import requests
import edge_tts
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import AudioFileClip, VideoClip, concatenate_videoclips


def parse_keys(env_name):
    raw = os.environ.get(env_name, "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def get_gemini_text_models(api_key):
    models = ["gemini-3.8-flash"]
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        res = requests.get(url, timeout=15)
        if res.status_code == 200:
            flash_models = []
            other_models = []
            for m in res.json().get("models", []):
                if "generateContent" not in m.get("supportedGenerationMethods", []):
                    continue
                name = m.get("name", "").replace("models/", "")
                lower = name.lower()
                if "gemini" not in lower:
                    continue
                if any(bad in lower for bad in ["embedding", "tts", "image", "veo", "aqa", "robotics"]):
                    continue
                if "flash" in lower:
                    flash_models.append(name)
                else:
                    other_models.append(name)
            for name in flash_models + other_models:
                if name not in models:
                    models.append(name)
    except Exception:
        pass
    return models[:5]


def get_gemini_image_models(api_key):
    """Mendeteksi model pembuat gambar (Gemini Image / Imagen) yang aktif di akun Google AI Studio."""
    img_models = []
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        res = requests.get(url, timeout=15)
        if res.status_code == 200:
            for m in res.json().get("models", []):
                name = m.get("name", "").replace("models/", "")
                lower = name.lower()
                if "veo" in lower:
                    continue
                if "image" in lower or "imagen" in lower:
                    img_models.append(name)
    except Exception:
        pass
    # Tambahkan fallback umum jika list tidak mengembalikan hasil
    for fallback in ["gemini-2.5-flash-image", "gemini-2.0-flash-exp-image-generation", "imagen-3.0-generate-002"]:
        if fallback not in img_models:
            img_models.append(fallback)
    return img_models[:5]


def get_groq_models(api_key):
    models = []
    try:
        res = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if res.status_code == 200:
            for m in res.json().get("data", []):
                mid = m.get("id", "")
                lower = mid.lower()
                if any(bad in lower for bad in ["whisper", "tts", "guard", "safeguard", "orpheus", "playai"]):
                    continue
                models.append(mid)
            models.sort(key=lambda x: (0 if any(k in x.lower() for k in ["70b", "120b", "32b", "20b"]) else 1, x))
    except Exception:
        pass
    return models[:5] if models else ["gpt-oss-20b"]


VOICE_MAP = {
    "female": "id-ID-GadisNeural",
    "male": "id-ID-ArdiNeural",
    "narrator": "id-ID-ArdiNeural",
}

EMOTION_PROSODY = {
    "sad": {"rate": "-12%", "pitch": "-4Hz"},
    "angry": {"rate": "+12%", "pitch": "+5Hz"},
    "happy": {"rate": "+6%", "pitch": "+3Hz"},
    "tense": {"rate": "+4%", "pitch": "-2Hz"},
    "calm": {"rate": "-5%", "pitch": "+0Hz"},
}


def get_drama_seed(drama_title):
    clean_title = drama_title.strip().lower().encode("utf-8")
    return int(hashlib.md5(clean_title).hexdigest()[:8], 16) % 900000 + 100000


def generate_drama_script(drama_title, story_flow, visual_style):
    system_prompt = (
        "Kamu adalah sutradara animasi drama 2D. Ubah alur cerita menjadi JSON murni tanpa teks lain.\n"
        "Aturan WAJIB:\n"
        "1. Buat bagian `characters` berisi deskripsi fisik & pakaian tetap tiap tokoh dalam bahasa Inggris singkat "
        "(contoh: '18yo Indonesian boy, messy black hair, dark blue jacket').\n"
        "2. Di setiap adegan dalam `scenes`, isi `active_characters` dengan nama tokoh yang muncul di layar, "
        "dan tulis `scene_action` dalam bahasa Inggris singkat (ekspresi wajah, pose, lokasi).\n"
        "3. `dialogue` dalam bahasa Indonesia yang natural dan menyentuh.\n"
        "4. Format JSON wajib persis seperti ini:\n"
        '{"characters": {"Rani": "deskripsi fisik tetap"}, '
        '"scenes": [{"speaker_name": "Rani", "gender": "female|male|narrator", "emotion": "sad|angry|happy|tense|calm", '
        '"active_characters": ["Rani"], "dialogue": "Dialog bahasa Indonesia", '
        '"scene_action": "setting and expression in English", "camera": "zoom_in|zoom_out|pan_right"}]}'
    )

    user_prompt = f"Judul Drama: {drama_title}\nGaya Gambar: {visual_style}\nAlur Cerita:\n{story_flow}"

    gemini_keys = parse_keys("GEMINI_API_KEY")
    groq_keys = parse_keys("GROQ_API_KEY")
    total_keys_checked = 0

    for idx, api_key in enumerate(gemini_keys, start=1):
        total_keys_checked += 1
        for model_name in get_gemini_text_models(api_key):
            try:
                print(f"[AI] Mencoba Gemini ({model_name}) - Kunci #{idx}/{len(gemini_keys)}...")
                gemini_url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model_name}:generateContent?key={api_key}"
                )
                res = requests.post(
                    gemini_url,
                    headers={"Content-Type": "application/json"},
                    json={
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": 0.4},
                    },
                    timeout=60,
                )
                if res.status_code == 200:
                    content = res.json()["candidates"][0]["content"]["parts"][0]["text"]
                    match = re.search(r"\{.*\}", content, re.DOTALL)
                    if match:
                        parsed = json.loads(match.group(0))
                        if isinstance(parsed, dict) and parsed.get("scenes"):
                            print(f"[AI] Berhasil membuat naskah via Gemini ({model_name})!")
                            return parsed
                else:
                    print(f"[AI] Gemini ({model_name}) gagal (HTTP {res.status_code}): {res.text[:140]}")
            except Exception as e:
                print(f"[AI] Gangguan pada Gemini ({model_name}): {e}")

    for idx, api_key in enumerate(groq_keys, start=1):
        total_keys_checked += 1
        for model_name in get_groq_models(api_key):
            try:
                print(f"[AI] Mencoba Groq ({model_name}) - Kunci #{idx}/{len(groq_keys)}...")
                res = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.4,
                    },
                    timeout=60,
                )
                if res.status_code == 200:
                    content = res.json()["choices"][0]["message"]["content"]
                    match = re.search(r"\{.*\}", content, re.DOTALL)
                    if match:
                        parsed = json.loads(match.group(0))
                        if isinstance(parsed, dict) and parsed.get("scenes"):
                            print(f"[AI] Berhasil membuat naskah via Groq ({model_name})!")
                            return parsed
                else:
                    print(f"[AI] Groq ({model_name}) gagal (HTTP {res.status_code}): {res.text[:140]}")
            except Exception as e:
                print(f"[AI] Gangguan pada Groq ({model_name}): {e}")

    if total_keys_checked == 0:
        raise RuntimeError("Belum ada GEMINI_API_KEY atau GROQ_API_KEY di GitHub Secrets.")
    raise RuntimeError(f"Semua {total_keys_checked} API key gagal merespons.")


async def synthesize_voice(text, gender, emotion, output_audio):
    clean_text = str(text or "").strip() or "..."
    voice = VOICE_MAP.get(gender, "id-ID-GadisNeural")
    prosody = EMOTION_PROSODY.get(emotion, {"rate": "+0%", "pitch": "+0Hz"})
    for _ in range(2):
        try:
            communicate = edge_tts.Communicate(
                text=clean_text, voice=voice, rate=prosody["rate"], pitch=prosody["pitch"]
            )
            await communicate.save(output_audio)
            return
        except Exception:
            await asyncio.sleep(1)

    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
            "-t", "2.5", "-q:a", "9", "-acodec", "libmp3lame", output_audio,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def save_raw_bytes_as_jpeg(raw_bytes, output_img):
    """Mengonversi gambar format apa pun (PNG/WebP/JPEG) ke file JPEG bersih."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    img.save(output_img, format="JPEG", quality=92)


def generate_via_gemini_image(prompt, aspect_ratio, output_img):
    """Membuat ilustrasi adegan menggunakan GEMINI_API_KEY yang sudah terpasang."""
    gemini_keys = parse_keys("GEMINI_API_KEY")
    for idx, api_key in enumerate(gemini_keys, start=1):
        for model_name in get_gemini_image_models(api_key):
            try:
                print(f"[Visual] Mencoba gambar via Gemini ({model_name}) - Kunci #{idx}...")
                if "imagen" in model_name.lower():
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{model_name}:predict?key={api_key}"
                    )
                    payload = {
                        "instances": [{"prompt": prompt}],
                        "parameters": {"sampleCount": 1, "aspectRatio": aspect_ratio},
                    }
                    res = requests.post(url, headers={"Content-Type": "application/json"}, json=payload, timeout=60)
                    if res.status_code == 200:
                        preds = res.json().get("predictions", [])
                        if preds and preds[0].get("bytesBase64Encoded"):
                            raw = base64.b64decode(preds[0]["bytesBase64Encoded"])
                            save_raw_bytes_as_jpeg(raw, output_img)
                            print(f"[Visual] Sukses menggambar via {model_name}!")
                            return True
                    else:
                        print(f"[Visual] {model_name} gagal (HTTP {res.status_code}): {res.text[:140]}")
                else:
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{model_name}:generateContent?key={api_key}"
                    )
                    payload = {
                        "contents": [{"parts": [{"text": f"Generate an illustration ({aspect_ratio} aspect ratio): {prompt}"}]}],
                        "generationConfig": {"responseModalities": ["IMAGE"]},
                    }
                    res = requests.post(url, headers={"Content-Type": "application/json"}, json=payload, timeout=60)
                    if res.status_code == 200:
                        candidates = res.json().get("candidates", [])
                        if candidates:
                            parts = candidates[0].get("content", {}).get("parts", [])
                            for part in parts:
                                inline = part.get("inlineData") or part.get("inline_data")
                                if inline and inline.get("data"):
                                    raw = base64.b64decode(inline["data"])
                                    save_raw_bytes_as_jpeg(raw, output_img)
                                    print(f"[Visual] Sukses menggambar via {model_name}!")
                                    return True
                    else:
                        print(f"[Visual] {model_name} gagal (HTTP {res.status_code}): {res.text[:140]}")
            except Exception as e:
                print(f"[Visual] Gangguan pada {model_name}: {e}")
    return False


def generate_via_aihorde(prompt, seed, output_img):
    """Cadangan generator gambar gratis komunitas (AI Horde) ukuran 512x512 tanpa API key."""
    headers = {
        "apikey": "0000000000",
        "Content-Type": "application/json",
        "Client-Agent": "PersonalDramaStudio:1.0:github",
    }
    payload = {
        "prompt": f"{prompt[:320]} ### ugly, deformed, blurry, bad anatomy, text, watermark",
        "params": {
            "width": 512,
            "height": 512,
            "steps": 16,
            "cfg_scale": 7.0,
            "seed": str(seed),
            "n": 1,
        },
        "nsfw": False,
        "r2": True,
    }
    try:
        print("[Visual] Menggambar lewat server cadangan gratis AI Horde (512x512)...")
        req = requests.post("https://aihorde.net/api/v2/generate/async", headers=headers, json=payload, timeout=25)
        if req.status_code != 202:
            print(f"[Visual] AI Horde menolak antrean (HTTP {req.status_code}): {req.text[:160]}")
            return False

        job_id = req.json().get("id")
        if not job_id:
            return False

        for step in range(30):  # Maksimal tunggu ~90 detik
            time.sleep(3)
            chk = requests.get(f"https://aihorde.net/api/v2/generate/check/{job_id}", headers=headers, timeout=15)
            if chk.status_code == 200:
                info = chk.json()
                if step % 3 == 0:
                    print(f"[Visual] Antrean AI Horde: posisi={info.get('queue_position')}, tunggu={info.get('wait_time')}d...")
                if info.get("done"):
                    st = requests.get(f"https://aihorde.net/api/v2/generate/status/{job_id}", headers=headers, timeout=15)
                    gens = st.json().get("generations", [])
                    if gens and gens[0].get("img"):
                        img_res = requests.get(gens[0]["img"], timeout=30)
                        if img_res.status_code == 200 and len(img_res.content) > 4000:
                            save_raw_bytes_as_jpeg(img_res.content, output_img)
                            print("[Visual] Berhasil mengunduh gambar dari AI Horde!")
                            return True
                    break
    except Exception as e:
        print(f"[Visual] AI Horde gangguan: {e}")
    return False


def fetch_scene_image(prompt, aspect_ratio, width, height, seed, output_img):
    # 1. Coba gambar via Gemini / Imagen (memakai GEMINI_API_KEY yang sudah ada)
    if generate_via_gemini_image(prompt, aspect_ratio, output_img):
        return

    # 2. Cadangan gratis tanpa kunci ke AI Horde (512x512 dengan seed terkunci)
    if generate_via_aihorde(prompt, seed, output_img):
        return

    # 3. Fallback terakhir (latar sinematik gelap)
    print("[Visual] Semua server gambar sedang sibuk, memakai latar sinematik cadangan.")
    img = Image.new("RGB", (width, height), (24, 28, 42))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        shade = int(20 + (y / height) * 35)
        draw.line([(0, y), (width, y)], fill=(shade, shade + 5, shade + 20))
    img.save(output_img)


def fit_image_cover(pil_img, target_size):
    """Menyesuaikan ukuran gambar agar memenuhi layar tanpa membuat wajah terlihat gepeng/tertarik."""
    tw, th = target_size
    sw, sh = pil_img.size
    scale = max(tw / sw, th / sh)
    nw, nh = int(sw * scale), int(sh * scale)
    resized = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - tw) // 2
    top = (nh - th) // 2
    return resized.crop((left, top, left + tw, top + th))


def draw_subtitle(pil_img, speaker, dialogue):
    img = pil_img.convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font_size = max(20, int(h * 0.029))
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        font_name = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(font_size * 0.85))
    except Exception:
        font_sub = ImageFont.load_default()
        font_name = font_sub

    wrap_width = 44 if w > h else 22
    wrapped = textwrap.fill(str(dialogue), width=wrap_width)
    lines = wrapped.split("\n")
    line_h = int(font_size * 1.32)
    box_h = (len(lines) + 1) * line_h + 28
    box_y0 = h - box_h - int(h * 0.05)
    box_y1 = h - int(h * 0.035)

    draw.rounded_rectangle([(int(w * 0.05), box_y0), (int(w * 0.95), box_y1)], radius=16, fill=(10, 12, 18, 195))
    draw.text((int(w * 0.08), box_y0 + 10), str(speaker).upper(), font=font_name, fill=(255, 210, 90, 255))

    curr_y = box_y0 + 10 + line_h
    for line in lines:
        draw.text((int(w * 0.08), curr_y), line, font=font_sub, fill=(255, 255, 255, 255))
        curr_y += line_h

    return Image.alpha_composite(img, overlay).convert("RGB")


def create_clip(image_path, audio_path, speaker, dialogue, camera_mode, target_size):
    audio = AudioFileClip(audio_path)
    duration = audio.duration + 0.6
    raw_img = Image.open(image_path).convert("RGB")
    base_img = fit_image_cover(raw_img, target_size)
    w, h = target_size

    def make_frame(t):
        progress = min(1.0, t / max(0.1, duration))
        if camera_mode == "zoom_in":
            scale = 1.0 + 0.12 * progress
        elif camera_mode == "zoom_out":
            scale = 1.12 - 0.12 * progress
        else:
            scale = 1.10

        new_w, new_h = int(w * scale), int(h * scale)
        zoomed = base_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        x_offset = int((new_w - w) * progress) if camera_mode == "pan_right" else (new_w - w) // 2
        y_offset = (new_h - h) // 2

        cropped = zoomed.crop((x_offset, y_offset, x_offset + w, y_offset + h))
        return np.array(draw_subtitle(cropped, speaker, dialogue))

    return VideoClip(make_frame, duration=duration).set_audio(audio)


async def main():
    os.makedirs("build", exist_ok=True)
    drama_title = os.environ.get("DRAMA_TITLE", "Senja di Stasiun")
    story_flow = os.environ.get("STORY_FLOW", "")
    visual_style = os.environ.get("VISUAL_STYLE", "2D modern anime drama illustration, cinematic lighting")
    aspect = os.environ.get("ASPECT_RATIO", "16:9")

    target_size = (1280, 720) if aspect == "16:9" else (720, 1280)
    drama_seed = get_drama_seed(drama_title)
    print(f"[Studio] Judul: '{drama_title}' | Kode Karakter (Seed): {drama_seed}")

    script_data = generate_drama_script(drama_title, story_flow, visual_style)
    char_bible = script_data.get("characters", {})
    scenes = script_data.get("scenes", [])

    clips = []
    for idx, sc in enumerate(scenes, start=1):
        print(f"[Render] Adegan {idx}/{len(scenes)}...")
        img_file = f"build/scene_{idx}.jpg"
        aud_file = f"build/voice_{idx}.mp3"

        active_chars = sc.get("active_characters", [])
        locked_traits = [f"{name} ({char_bible[name]})" for name in active_chars if name in char_bible]
        char_desc = ", ".join(locked_traits)
        scene_action = sc.get("scene_action", "emotional drama scene")

        full_prompt = f"{visual_style}, {char_desc}, {scene_action}, consistent character design"
        fetch_scene_image(full_prompt, aspect, target_size[0], target_size[1], drama_seed, img_file)
        await synthesize_voice(sc.get("dialogue", ""), sc.get("gender", "female"), sc.get("emotion", "calm"), aud_file)

        clips.append(
            create_clip(
                img_file,
                aud_file,
                sc.get("speaker_name", "Narator"),
                sc.get("dialogue", ""),
                sc.get("camera", "zoom_in"),
                target_size,
            )
        )

    final_video = concatenate_videoclips(clips, method="compose")
    final_video.write_videofile("drama_output.mp4", fps=24, codec="libx264", audio_codec="aac", threads=4)


if __name__ == "__main__":
    asyncio.run(main())
