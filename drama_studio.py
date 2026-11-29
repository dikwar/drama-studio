import asyncio
import hashlib
import json
import os
import re
import textwrap
import urllib.parse
import numpy as np
import requests
import edge_tts
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import AudioFileClip, VideoClip, concatenate_videoclips


def parse_keys(env_name):
    raw = os.environ.get(env_name, "")
    return [k.strip() for k in raw.split(",") if k.strip()]


PROVIDERS = [
    {
        "name": "Groq Free",
        "type": "openai",
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "keys": parse_keys("GROQ_API_KEY"),
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
    },
    {
        "name": "Gemini Free",
        "type": "gemini",
        "keys": parse_keys("GEMINI_API_KEY"),
        "models": ["gemini-2.5-flash", "gemini-2.0-flash"],
    },
]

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
        "1. Buat bagian `characters` berisi deskripsi fisik & pakaian tetap tiap tokoh dalam bahasa Inggris "
        "(contoh: '18yo Indonesian girl, short black bob hair, yellow sweater').\n"
        "2. Di setiap adegan dalam `scenes`, isi `active_characters` dengan nama tokoh yang muncul di layar, "
        "dan tulis `scene_action` dalam bahasa Inggris (ekspresi wajah, pose, lokasi).\n"
        "3. `dialogue` dalam bahasa Indonesia yang natural dan menyentuh.\n"
        "4. Format JSON wajib persis seperti ini:\n"
        '{"characters": {"Rani": "deskripsi fisik tetap"}, '
        '"scenes": [{"speaker_name": "Rani", "gender": "female|male|narrator", "emotion": "sad|angry|happy|tense|calm", '
        '"active_characters": ["Rani"], "dialogue": "Dialog bahasa Indonesia", '
        '"scene_action": "setting and expression in English", "camera": "zoom_in|zoom_out|pan_right"}]}'
    )

    user_prompt = f"Judul Drama: {drama_title}\nGaya Gambar: {visual_style}\nAlur Cerita:\n{story_flow}"

    total_keys_checked = 0
    for p in PROVIDERS:
        keys = p["keys"]
        if not keys:
            continue

        for idx, api_key in enumerate(keys, start=1):
            total_keys_checked += 1
            for model_name in p["models"]:
                try:
                    print(f"[AI] Mencoba {p['name']} ({model_name}) - Kunci #{idx}/{len(keys)}...")
                    if p["type"] == "openai":
                        res = requests.post(
                            p["url"],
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
                    else:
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
                        data = res.json()
                        if p["type"] == "openai":
                            content = data["choices"][0]["message"]["content"]
                        else:
                            content = data["candidates"][0]["content"]["parts"][0]["text"]

                        match = re.search(r"\{.*\}", content, re.DOTALL)
                        if match:
                            parsed = json.loads(match.group(0))
                            print(f"[AI] Berhasil membuat naskah via {p['name']} ({model_name})!")
                            return parsed
                    else:
                        print(f"[AI] Gagal (HTTP {res.status_code}): {res.text[:180]}")
                except Exception as e:
                    print(f"[AI] Gangguan pada {p['name']} ({model_name}): {e}")

    if total_keys_checked == 0:
        raise RuntimeError("Belum ada GROQ_API_KEY atau GEMINI_API_KEY di GitHub Secrets.")
    raise RuntimeError(f"Semua {total_keys_checked} API key gagal merespons. Cek detail log di atas.")


async def synthesize_voice(text, gender, emotion, output_audio):
    voice = VOICE_MAP.get(gender, "id-ID-GadisNeural")
    prosody = EMOTION_PROSODY.get(emotion, {"rate": "+0%", "pitch": "+0Hz"})
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=prosody["rate"], pitch=prosody["pitch"])
    await communicate.save(output_audio)


def fetch_scene_image(prompt, width, height, seed, output_img):
    encoded = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width={width}&height={height}&seed={seed}&nologo=true"
    try:
        r = requests.get(url, timeout=45)
        if r.status_code == 200 and len(r.content) > 5000:
            with open(output_img, "wb") as f:
                f.write(r.content)
            return
    except Exception:
        pass

    img = Image.new("RGB", (width, height), (24, 28, 42))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        shade = int(20 + (y / height) * 35)
        draw.line([(0, y), (width, y)], fill=(shade, shade + 5, shade + 20))
    img.save(output_img)


def draw_subtitle(pil_img, speaker, dialogue):
    img = pil_img.convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font_size = max(24, int(h * 0.036))
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        font_name = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(font_size * 0.85))
    except Exception:
        font_sub = ImageFont.load_default()
        font_name = font_sub

    wrapped = textwrap.fill(dialogue, width=38 if w > h else 26)
    lines = wrapped.split("\n")
    line_h = int(h * 0.048)
    box_h = (len(lines) + 1) * line_h + 30
    box_y0 = h - box_h - int(h * 0.06)
    box_y1 = h - int(h * 0.04)

    draw.rounded_rectangle([(int(w * 0.06), box_y0), (int(w * 0.94), box_y1)], radius=18, fill=(10, 12, 18, 185))
    draw.text((int(w * 0.09), box_y0 + 12), speaker.upper(), font=font_name, fill=(255, 210, 90, 255))

    curr_y = box_y0 + 12 + line_h
    for line in lines:
        draw.text((int(w * 0.09), curr_y), line, font=font_sub, fill=(255, 255, 255, 255))
        curr_y += line_h

    return Image.alpha_composite(img, overlay).convert("RGB")


def create_clip(image_path, audio_path, speaker, dialogue, camera_mode, target_size):
    audio = AudioFileClip(audio_path)
    duration = audio.duration + 0.6
    base_img = Image.open(image_path).convert("RGB").resize(target_size, Image.Resampling.LANCZOS)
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

        full_prompt = f"{visual_style}, {char_desc}, {sc['scene_action']}, consistent character design"
        fetch_scene_image(full_prompt, target_size[0], target_size[1], drama_seed, img_file)
        await synthesize_voice(sc["dialogue"], sc.get("gender", "female"), sc.get("emotion", "calm"), aud_file)

        clips.append(
            create_clip(
                img_file,
                aud_file,
                sc.get("speaker_name", "Narator"),
                sc["dialogue"],
                sc.get("camera", "zoom_in"),
                target_size,
            )
        )

    final_video = concatenate_videoclips(clips, method="compose")
    final_video.write_videofile("drama_output.mp4", fps=24, codec="libx264", audio_codec="aac", threads=4)


if __name__ == "__main__":
    asyncio.run(main())
