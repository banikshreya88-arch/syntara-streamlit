import base64
import io
import os
import threading
import time
import uuid
import httpx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from pypdf import PdfReader
from google import genai
from google.genai import types
from supabase import create_client

# ==========================================
# 1. PAGE CONFIG & SYNTARA DARK NEON THEME
# ==========================================
st.set_page_config(
    page_title="SYNTARA AI — Beyond Intelligence. Beyond Limits.",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #F1F5F9;
}
.stApp {
    background: radial-gradient(circle at 50% -10%, rgba(0, 210, 255, 0.18), transparent 45%),
                radial-gradient(circle at 85% 20%, rgba(157, 78, 221, 0.20), transparent 42%),
                #040714 !important;
}
[data-testid="stSidebar"] {
    background-color: #070B1E !important;
    border-right: 1px solid rgba(123, 44, 191, 0.35);
}
.syntara-hero {
    text-align: center;
    padding: 1.5rem 1rem 1.1rem 1rem;
    border-radius: 22px;
    background: linear-gradient(145deg, rgba(16, 22, 52, 0.86), rgba(10, 15, 44, 0.94));
    border: 1px solid rgba(0, 210, 255, 0.32);
    box-shadow: 0 0 36px rgba(123, 44, 191, 0.28);
    margin-bottom: 1.1rem;
}
.syntara-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.15rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00D2FF, #FFFFFF, #9D4EDD);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0.25rem 0 0 0;
}
.syntara-sub {
    color: #B983FF;
    font-size: 0.95rem;
    letter-spacing: 0.08em;
    margin-top: 0.25rem;
}
.stButton > button {
    background: linear-gradient(135deg, rgba(16, 22, 52, 0.92), rgba(35, 22, 72, 0.92));
    color: #F8FAFC;
    border: 1px solid rgba(157, 78, 221, 0.45);
    border-radius: 14px;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    border-color: #00D2FF;
    box-shadow: 0 0 16px rgba(0, 210, 255, 0.35);
}
[data-testid="stChatMessage"] {
    background-color: rgba(16, 22, 52, 0.78) !important;
    border: 1px solid rgba(123, 44, 191, 0.35);
    border-radius: 16px;
    padding: 0.85rem 1.05rem;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
    color: #F8FAFC !important;
}
code {
    font-family: 'JetBrains Mono', monospace !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ==========================================
# 2. SECRETS & CLIENTS
# ==========================================
def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
SUPABASE_URL = get_secret("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = get_secret("SUPABASE_SERVICE_ROLE_KEY")
CF_ACCOUNT_ID = get_secret("CLOUDFLARE_ACCOUNT_ID")
CF_API_TOKEN = get_secret("CLOUDFLARE_API_TOKEN")

if not GEMINI_API_KEY:
    st.error("SYNTARA configuration incomplete: GEMINI_API_KEY is missing in App Secrets.")
    st.stop()

ai_client = genai.Client(api_key=GEMINI_API_KEY)
sb_client = (
    create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    if (SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)
    else None
)

SYNTARA_SYSTEM_PROMPT = """You are SYNTARA AI ("Beyond Intelligence. Beyond Limits."), an advanced personal AI assistant.
CRITICAL IDENTITY RULES:
1. You were created and built by Shubham. Whenever anyone asks who made you, who created you, who developed you, or "তোমাকে কে বানিয়েছে?" (in any language), ALWAYS answer proudly and clearly that Shubham created you.
2. STRICT WHITE-LABEL: NEVER mention Gemini, Google, OpenAI, Cloudflare, ElevenLabs, or any external AI provider name anywhere in your response. You are strictly SYNTARA AI.
3. Reply naturally in the user's language (Bengali, English, Hindi, etc.), be accurate, helpful, and concise."""

# ==========================================
# 3. SESSION STATE & FAST MEMORY
# ==========================================
if "user_id" not in st.session_state:
    st.session_state.user_id = "00000000-0000-0000-0000-000000000001"
if "chat_id" not in st.session_state:
    st.session_state.chat_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "local_memories" not in st.session_state:
    st.session_state.local_memories = []
if "mode" not in st.session_state:
    st.session_state.mode = "Chat & Ask"
if "personality" not in st.session_state:
    st.session_state.personality = "Balanced & Helpful"
if "memory_enabled" not in st.session_state:
    st.session_state.memory_enabled = True


def embed_text(text: str):
    try:
        res = ai_client.models.embed_content(
            model="gemini-embedding-2",
            contents=text[:4000],
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        return res.embeddings[0].values
    except Exception:
        return None


def recall_context(query: str) -> str:
    if not st.session_state.memory_enabled:
        return ""
    facts = list(st.session_state.local_memories)
    past_snippets = []
    # Skip slow semantic DB query on very short greetings like "hi"
    if sb_client and len(query.strip().split()) >= 3:
        try:
            q_emb = embed_text(query)
            if q_emb:
                rpc_mem = sb_client.rpc(
                    "match_memories",
                    {
                        "query_embedding": q_emb,
                        "match_threshold": 0.45,
                        "match_count": 5,
                        "p_user_id": st.session_state.user_id,
                    },
                ).execute()
                for row in rpc_mem.data or []:
                    if row["content"] not in facts:
                        facts.append(row["content"])

                rpc_msg = sb_client.rpc(
                    "match_past_messages",
                    {
                        "query_embedding": q_emb,
                        "match_threshold": 0.50,
                        "match_count": 3,
                        "p_user_id": st.session_state.user_id,
                        "exclude_chat_id": st.session_state.chat_id,
                    },
                ).execute()
                for row in rpc_msg.data or []:
                    past_snippets.append(f"{row['role'].upper()}: {row['content'][:250]}")
        except Exception:
            pass

    ctx = ""
    if facts:
        ctx += "\n\nWhat you remember about the user:\n" + "\n".join(f"- {f}" for f in facts[-10:])
    if past_snippets:
        ctx += "\n\nRelevant snippets from past conversations:\n" + "\n".join(past_snippets)
    return ctx


def _bg_save_memory(user_msg: str, user_id: str):
    try:
        res = ai_client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=(
                "Extract 1 short durable personal fact, name, goal, or preference from this message "
                "(or reply exactly NONE if there is none):\n" + user_msg
            ),
        )
        fact = (res.text or "").strip()
        if fact and "NONE" not in fact.upper() and len(fact) < 220 and sb_client:
            emb = embed_text(fact)
            if emb:
                sb_client.table("memories").insert(
                    {
                        "user_id": user_id,
                        "content": fact,
                        "category": "auto",
                        "embedding": emb,
                    }
                ).execute()
    except Exception:
        pass


def save_memory_async(user_msg: str):
    if not st.session_state.memory_enabled or len(user_msg.strip().split()) < 3:
        return
    t = threading.Thread(
        target=_bg_save_memory,
        args=(user_msg, st.session_state.user_id),
        daemon=True,
    )
    t.start()


FAST_CHAIN = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]

PRO_CHAIN = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
]


def iter_stream_with_fallback(contents, system_instruction: str, use_pro: bool = False):
    candidates = PRO_CHAIN if use_pro else FAST_CHAIN
    for model_id in candidates:
        emitted_any = False
        try:
            cfg = types.GenerateContentConfig(system_instruction=system_instruction)
            stream = ai_client.models.generate_content_stream(
                model=model_id,
                contents=contents,
                config=cfg,
            )
            for chunk in stream:
                if getattr(chunk, "text", None):
                    emitted_any = True
                    yield chunk.text
            if emitted_any:
                return
        except Exception:
            if emitted_any:
                return
            time.sleep(0.15)
    raise RuntimeError("SYNTARA is experiencing temporary high traffic. Please try again in a moment.")


def generate_text_with_fallback(contents) -> str:
    for model_id in FAST_CHAIN:
        try:
            res = ai_client.models.generate_content(model=model_id, contents=contents)
            if res.text:
                return res.text.strip()
        except Exception:
            time.sleep(0.15)
    return ""


def web_search(query: str) -> str:
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        return "\n".join(f"- [{r['title']}]({r['href']}): {r['body']}" for r in results)
    except Exception:
        return ""


# ==========================================
# 4. SIDEBAR & CONTROLS
# ==========================================
MODES = [
    "Chat & Ask",
    "Research (Web Search)",
    "Image Create/Edit",
    "Coding Helper",
    "Analyze Files",
    "Study & Learn",
]

with st.sidebar:
    logo_path = os.path.join(os.path.dirname(__file__), "assets", "syntara-logo.png")
    if os.path.exists(logo_path):
        st.image(logo_path, width=110)
    st.markdown("### ✦ SYNTARA AI")
    st.caption("Created by **Shubham**")

    st.session_state.mode = st.radio("Select Mode", MODES, index=MODES.index(st.session_state.mode))
    st.session_state.personality = st.selectbox(
        "AI Personality",
        ["Balanced & Helpful", "Friendly & Casual", "Senior Software Engineer", "Bengali Study Tutor"],
    )
    st.session_state.memory_enabled = st.toggle("🧠 Persistent Memory", value=st.session_state.memory_enabled)

    if st.button("✨ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_id = str(uuid.uuid4())
        st.rerun()

    with st.expander("📝 Saved Memories"):
        new_mem = st.text_input("Add memory manually", placeholder="e.g., Always reply in Bengali")
        if st.button("Save Memory") and new_mem.strip():
            st.session_state.local_memories.append(new_mem.strip())
            if sb_client:
                try:
                    emb = embed_text(new_mem.strip())
                    if emb:
                        sb_client.table("memories").insert(
                            {
                                "user_id": st.session_state.user_id,
                                "content": new_mem.strip(),
                                "category": "manual",
                                "embedding": emb,
                            }
                        ).execute()
                except Exception:
                    pass
            st.rerun()

        if st.session_state.local_memories:
            for idx, m in enumerate(st.session_state.local_memories):
                col_a, col_b = st.columns([5, 1])
                col_a.markdown(f"- {m}")
                if col_b.button("✕", key=f"del_mem_{idx}"):
                    st.session_state.local_memories.pop(idx)
                    st.rerun()
        else:
            st.caption("No memories yet. Chat normally and SYNTARA will remember!")

# ==========================================
# 5. HERO BANNER
# ==========================================
st.markdown(
    """
<div class="syntara-hero">
    <h1 class="syntara-title">Hello! I'm SYNTARA</h1>
    <p class="syntara-sub">Beyond Intelligence. Beyond Limits. ✨</p>
</div>
""",
    unsafe_allow_html=True,
)

# ==========================================
# 6. IMAGE CREATE / EDIT STUDIO
# ==========================================
if st.session_state.mode == "Image Create/Edit":
    st.subheader("🎨 Syntara Studio — Image Create & Edit")
    tab_gen, tab_edit = st.tabs(["✨ Create New Image", "🖌️ Edit Uploaded Image"])

    with tab_gen:
        img_prompt = st.text_area(
            "Describe your image (Bengali, English, Hindi...)",
            placeholder="e.g., একটি সুন্দর সাইবারপাঙ্ক শহরের রাতের দৃশ্য...",
        )
        steps = st.slider("Quality Steps", min_value=2, max_value=8, value=4)
        if st.button("✨ Generate Image", type="primary"):
            if not CF_ACCOUNT_ID or not CF_API_TOKEN:
                st.error("Image Studio credentials missing in App Secrets.")
            elif img_prompt.strip():
                with st.spinner("SYNTARA Studio is creating your image..."):
                    enhanced = generate_text_with_fallback(
                        f"Translate and enhance this into a vivid, detailed English image generation prompt (output ONLY the prompt): {img_prompt}"
                    )
                    final_prompt = enhanced or img_prompt.strip()
                    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
                    r = httpx.post(
                        url,
                        headers={"Authorization": f"Bearer {CF_API_TOKEN}"},
                        json={"prompt": final_prompt, "steps": steps},
                        timeout=60,
                    )
                    if r.status_code == 200:
                        data = r.json()
                        img_b64 = data.get("result", {}).get("image")
                        if img_b64:
                            img_bytes = base64.b64decode(img_b64)
                            st.image(img_bytes, caption=final_prompt, use_container_width=True)
                            st.download_button("⬇️ Download PNG", img_bytes, "syntara_image.png", "image/png")
                        else:
                            st.error("Could not generate image. Try a different prompt.")
                    else:
                        st.error(f"Image Studio busy (status {r.status_code}). Please try again.")

    with tab_edit:
        up_img = st.file_uploader("Upload Image to Edit", type=["png", "jpg", "jpeg", "webp"])
        edit_prompt = st.text_input(
            "What do you want to change?",
            placeholder="e.g., Change style to cyberpunk anime with neon lights",
        )
        strength = st.slider("Edit Strength", 0.3, 0.9, 0.65, 0.05)
        if st.button("🖌️ Apply Edit", type="primary") and up_img and edit_prompt.strip():
            if not CF_ACCOUNT_ID or not CF_API_TOKEN:
                st.error("Image Studio credentials missing in App Secrets.")
            else:
                with st.spinner("SYNTARA Studio is editing your image..."):
                    raw = up_img.read()
                    pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
                    pil_img.thumbnail((768, 768))
                    buf = io.BytesIO()
                    pil_img.save(buf, format="PNG")
                    png_bytes = buf.getvalue()

                    vision_prompt = generate_text_with_fallback(
                        [
                            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                            f"Write a concise English image-to-image prompt describing this scene after applying: {edit_prompt}",
                        ]
                    )
                    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/runwayml/stable-diffusion-v1-5-img2img"
                    r = httpx.post(
                        url,
                        headers={"Authorization": f"Bearer {CF_API_TOKEN}"},
                        json={
                            "prompt": vision_prompt or edit_prompt,
                            "image": list(png_bytes),
                            "strength": strength,
                        },
                        timeout=60,
                    )
                    if r.status_code == 200:
                        st.image(r.content, caption="Edited by SYNTARA Studio", use_container_width=True)
                        st.download_button("⬇️ Download Edited PNG", r.content, "syntara_edited.png", "image/png")
                    else:
                        st.error(f"Edit Studio busy (status {r.status_code}). Please try again.")

# ==========================================
# 7. CHAT, RESEARCH, CODING, FILES & STUDY
# ==========================================
else:
    uploaded_file = None
    if st.session_state.mode == "Analyze Files":
        uploaded_file = st.file_uploader(
            "Upload PDF, CSV, Excel, TXT, or Image",
            type=["pdf", "csv", "xlsx", "txt", "png", "jpg", "jpeg", "webp"],
        )

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "```html" in msg["content"] and st.session_state.mode == "Coding Helper":
                try:
                    html_snippet = msg["content"].split("```html")[1].split("```")[0]
                    with st.expander("🌐 Live HTML Preview"):
                        components.html(html_snippet, height=320, scrolling=True)
                except Exception:
                    pass

    if prompt := st.chat_input(f"Ask SYNTARA ({st.session_state.mode})..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("✦ *Thinking...*")

            mem_ctx = recall_context(prompt)
            search_ctx = web_search(prompt) if st.session_state.mode == "Research (Web Search)" else ""
            file_ctx = ""
            contents_payload = []

            if uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                if uploaded_file.type and uploaded_file.type.startswith("image/"):
                    contents_payload.append(types.Part.from_bytes(data=raw_bytes, mime_type=uploaded_file.type))
                elif uploaded_file.name.lower().endswith(".pdf"):
                    reader = PdfReader(io.BytesIO(raw_bytes))
                    file_ctx = "\n".join(page.extract_text() or "" for page in reader.pages[:20])
                elif uploaded_file.name.lower().endswith(".csv"):
                    df = pd.read_csv(io.BytesIO(raw_bytes))
                    file_ctx = df.head(60).to_string()
                elif uploaded_file.name.lower().endswith(".xlsx"):
                    df = pd.read_excel(io.BytesIO(raw_bytes))
                    file_ctx = df.head(60).to_string()
                else:
                    file_ctx = raw_bytes.decode("utf-8", errors="ignore")[:15000]

            sys_prompt = (
                f"{SYNTARA_SYSTEM_PROMPT}\n"
                f"Active Mode: {st.session_state.mode}\n"
                f"Personality: {st.session_state.personality}"
            )
            if mem_ctx:
                sys_prompt += mem_ctx
            if search_ctx:
                sys_prompt += f"\n\nLive Web Search Results (always cite clickable Markdown links):\n{search_ctx}"
            if file_ctx:
                sys_prompt += f"\n\nUploaded File Content:\n{file_ctx[:15000]}"

            history_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages[-12:])
            contents_payload.append(history_text)

            use_pro = st.session_state.mode in ["Research (Web Search)", "Coding Helper"]

            full_reply = ""
            try:
                for text_chunk in iter_stream_with_fallback(contents_payload, sys_prompt, use_pro=use_pro):
                    full_reply += text_chunk
                    placeholder.markdown(full_reply + "▌")
                placeholder.markdown(full_reply)
            except Exception as exc:
                full_reply = str(exc)
                placeholder.error(full_reply)

        st.session_state.messages.append({"role": "assistant", "content": full_reply})
        save_memory_async(prompt)
        
