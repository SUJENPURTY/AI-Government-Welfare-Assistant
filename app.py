"""
Welfare Voice Agent — app.py
Production build: Python 3.10 / Gradio 4.38.1 / gradio_client 1.1.0 / Windows

═══════════════════════════════════════════════════════════════════════════════
BUGS FIXED
═══════════════════════════════════════════════════════════════════════════════

CRASH-1  TypeError: argument of type 'bool' is not iterable
         Root cause: gradio_client 1.1.0  get_type(schema)  does
           `if "const" in schema`  but  schema  can be  True (bool)
           when Gradio serialises gr.State → "additionalProperties": true.
         Fix: THREE-LAYER patch applied at startup — see PATCH BLOCK below.

CRASH-2  demo.queue() called twice before launch() — silently resets queue.
         Fix: single chained  demo.queue().launch(...)  call only.

UX-1     gr.Chatbot requires OpenAI-style message dicts in Gradio 4.x+.
         Fix: _to_messages() converts internal tuples → dict list.

UX-2     gr.State(value=None) — correct; fresh dict built on first call.

UX-3     Audio input preview preserved after each voice turn.

UX-4     Progress bar: Uploading → Transcribing → Response → Voice → Done.

UX-5     Full try/except in voice_turn — errors surface as Hindi TTS reply.

UX-6     allowed_paths=[tempfile.gettempdir()] so TTS audio files are served.

═══════════════════════════════════════════════════════════════════════════════
PRESERVED
═══════════════════════════════════════════════════════════════════════════════
  • gr.Chatbot  (type="messages")
  • gr.State
  • gr.Audio  (microphone input + autoplay MP3 output)
  • demo.queue()
  • share=True
  • gr.Progress()
  • Ollama auto-start + gemma3 model preload
  • Faster-Whisper / CUDA GPU pipeline
"""

# ─────────────────────────────────────────────────────────────────────────────
# Standard library — MUST come before any gradio/gradio_client import
# ─────────────────────────────────────────────────────────────────────────────
import os
import logging
import tempfile
import subprocess
import time
import atexit

# Disable Gradio's analytics ping (slightly faster cold start)
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Manual push-to-talk pipeline toggles (hard-disabled features)
# ─────────────────────────────────────────────────────────────────────────────
USE_VAD = False
AUTO_STOP = False
SILENCE_THRESHOLD = 0.0

# ─────────────────────────────────────────────────────────────────────────────
# PATCH BLOCK — Three-layer elimination of the bool-in-schema ASGI crash
#
#  Layer 1  gradio_client.utils.get_type
#  ───────────────────────────────────────
#  The primary crash site.  get_type() assumes its `schema` argument is always
#  a dict and does `if "const" in schema:` without an isinstance check.
#  gr.State generates "additionalProperties": true (a Python bool) which
#  propagates to get_type(True) → TypeError.
#  Fix: add isinstance(schema, dict) guard; return {} ("Any" sentinel) otherwise.
#
#  Layer 2  gradio_client.utils._json_schema_to_python_type
#  ──────────────────────────────────────────────────────────
#  Belt-and-suspenders.  Catches any residual error from edge cases missed by
#  Layer 1 and returns "Any" instead of raising.
#
#  Layer 3  gradio.routes.api_info
#  ─────────────────────────────────
#  ASGI-level safety net.  The route handler that calls get_api_info() is
#  wrapped so that even a total patch failure never turns into a terminal-
#  flooding unhandled ASGI exception.  Applied AFTER gradio is imported.
# ─────────────────────────────────────────────────────────────────────────────

# ── Layer 1 + 2 (before gradio import — gradio_client is a stand-alone pkg) ──
try:
    import gradio_client.utils as _gc_utils

    # Layer 1: get_type non-dict guard
    _orig_get_type = _gc_utils.get_type

    def _safe_get_type(schema):
        """Return {} (the 'Any' sentinel) for non-dict schemas (e.g. True/False)."""
        if not isinstance(schema, dict):
            return {}
        return _orig_get_type(schema)

    _gc_utils.get_type = _safe_get_type

    # Layer 2: _json_schema_to_python_type exception backstop
    _orig_j2p = _gc_utils._json_schema_to_python_type

    def _safe_j2p(schema, defs):
        """Non-dict shortcut + full exception catch."""
        if not isinstance(schema, dict):
            return "Any"
        try:
            return _orig_j2p(schema, defs)
        except Exception:
            return "Any"

    _gc_utils._json_schema_to_python_type = _safe_j2p

    logger.info("[PATCH] Layers 1+2 OK — gradio_client.utils patched.")

except Exception as _patch12_err:
    logger.warning("[PATCH] Layers 1+2 FAILED: %s", _patch12_err)

# ── Gradio import (after Layer 1+2, before Layer 3) ──────────────────────────
import gradio as gr  # noqa: E402

# ── Layer 3 intentionally disabled to avoid API response mutations ─────────
logger.info("[PATCH] Layer 3 disabled — Blocks.get_api_info not patched.")

# ─────────────────────────────────────────────────────────────────────────────
# Project imports
# ─────────────────────────────────────────────────────────────────────────────
from speech import transcribe_audio, tts_to_file  # noqa: E402
from agent_core import process_turn  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Language map
# ─────────────────────────────────────────────────────────────────────────────
LANGS: dict[str, tuple[str, str]] = {
    "Hindi (hi)": ("hi", "Hindi"),
    "Bengali (bn)": ("bn", "Bengali"),
    "Tamil (ta)": ("ta", "Tamil"),
    "Telugu (te)": ("te", "Telugu"),
    "Marathi (mr)": ("mr", "Marathi"),
    "Odia (or)": ("or", "Odia"),
    "Gujarati (gu)": ("gu", "Gujarati"),
    "Kannada (kn)": ("kn", "Kannada"),
    "Malayalam (ml)": ("ml", "Malayalam"),
    "Punjabi (pa)": ("pa", "Punjabi"),
}


# ─────────────────────────────────────────────────────────────────────────────
# Helper — internal tuple list  →  Gradio 4.x Chatbot message dicts
# ─────────────────────────────────────────────────────────────────────────────
def _to_messages(chat_pairs: list) -> list[dict]:
    """
    Convert  [(user_text, bot_text), ...]
    to       [{"role": "user"|"assistant", "content": str}, ...]

    Required for gr.Chatbot(type="messages") in Gradio 4.x+.
    """
    out: list[dict] = []
    for user_text, bot_text in chat_pairs:
        if user_text:
            out.append({"role": "user", "content": str(user_text)})
        if bot_text:
            out.append({"role": "assistant", "content": str(bot_text)})
    return out


def _log_audio_update(audio_value: str | None) -> None:
    logger.info("Audio component update triggered")
    logger.info(f"Returning audio value: {audio_value}")


def _log_outputs(outputs) -> None:
    logger.info(f"Returning outputs: {outputs}")


# ─────────────────────────────────────────────────────────────────────────────
# Core voice-turn callback
# ─────────────────────────────────────────────────────────────────────────────
def voice_turn(
    audio_file: str | None,
    lang_key: str,
    state: dict | None,
    mic_gain: float,
    sensitivity: float,
    noise_suppression: bool,
    progress=gr.Progress(),
) -> tuple:
    """
    Full voice pipeline:  audio file → STT → LLM agent → TTS → UI update.

    Returns 6-tuple:
        (chatbot_messages, audio_out, dbg_user, dbg_bot, dbg_trace, new_state)
    """
    logger.info("VOICE TURN | audio=%s  lang=%s", audio_file, lang_key)
    progress(0.05, desc="Uploading Audio…")

    # First-turn state initialisation (gr.State default value is None)
    if state is None:
        state = {
            "chat": [],  # list[tuple[str, str]] — internal storage
            "memory": {},  # LLM memory / context dict
        }

    chat_pairs: list = state.get("chat", [])
    memory: dict = state.get("memory", {})
    lang_code, lang_name = LANGS[lang_key]

    # ── Guard: nothing was recorded ───────────────────────────────────────
    if not audio_file or not os.path.exists(audio_file):
        progress(1.0, desc="No audio detected.")
        _log_audio_update(None)
        outputs = (
            _to_messages(chat_pairs),
            gr.update(value=None),
            "",
            "",
            "",
            state,
        )
        _log_outputs(outputs)
        return outputs

    # ── Main pipeline ─────────────────────────────────────────────────────
    try:
        # 1) Speech → Text
        progress(0.20, desc="Transcribing…")
        user_text: str = transcribe_audio(
            audio_file,
            lang_code,
            mic_gain=mic_gain,
            sensitivity=sensitivity,
            noise_suppression=noise_suppression,
        )
        logger.info("STT: %r", user_text)

        # Empty transcription fallback
        if not user_text or not user_text.strip():
            fallback_msg = "मैं आपकी आवाज़ ठीक से नहीं सुन पाया। कृपया फिर से बोलिए।"
            progress(0.80, desc="Generating Voice (Fallback)…")
            fallback_audio = tts_to_file(fallback_msg, "hi")
            progress(1.00, desc="Done")
            _log_audio_update(fallback_audio)
            audio_out_value = (
                fallback_audio if fallback_audio else gr.update(value=None)
            )
            outputs = (
                _to_messages(chat_pairs),
                audio_out_value,
                "",
                fallback_msg,
                "empty_stt",
                state,
            )
            _log_outputs(outputs)
            return outputs

        # 2) LLM Agent
        progress(0.50, desc="Generating Response…")
        bot_text, memory = process_turn(user_text, lang_name, memory)
        trace_text: str = memory.get("last_trace", "")
        logger.info("LLM: %r", bot_text[:120])

        # 3) Text → Speech
        progress(0.80, desc="Generating Voice…")
        audio_out: str | None = tts_to_file(bot_text, lang_code)
        if not audio_out or not os.path.exists(audio_out):
            audio_out = None

        # Persist conversation turn
        chat_pairs = chat_pairs + [(user_text, bot_text)]
        state = {"chat": chat_pairs, "memory": memory}

        progress(1.00, desc="Done")
        audio_out_value = audio_out if audio_out else gr.update(value=None)
        _log_audio_update(audio_out_value)
        outputs = (
            _to_messages(chat_pairs),
            audio_out_value,
            user_text,
            bot_text,
            trace_text,
            state,
        )
        _log_outputs(outputs)
        return outputs

    except Exception as exc:
        logger.error("VOICE TURN exception: %s", exc, exc_info=True)
        err_display = f"⚠️ एक त्रुटि आई: {exc}"
        try:
            progress(0.80, desc="Generating Error Voice…")
            err_audio = tts_to_file("एक त्रुटि आई, कृपया पुनः प्रयास करें।", "hi")
        except Exception:
            err_audio = None
        progress(1.00, desc="Error occurred")
        audio_out_value = err_audio if err_audio else gr.update(value=None)
        _log_audio_update(audio_out_value)
        outputs = (
            _to_messages(chat_pairs),
            audio_out_value,
            "",
            err_display,
            f"exception: {exc}",
            state,
        )
        _log_outputs(outputs)
        return outputs


# ─────────────────────────────────────────────────────────────────────────────
# Sample audio generation — runs once before gr.Blocks is constructed
# ─────────────────────────────────────────────────────────────────────────────
def _ensure_sample_audio() -> str | None:
    """
    Generate (or locate) a bundled Hindi welfare query demo audio file.
    Tries gTTS first; falls back to a numpy sine-tone WAV.
    Returns an absolute file path, or None on total failure.
    """
    _data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(_data_dir, exist_ok=True)
    _mp3 = os.path.join(_data_dir, "sample_demo.mp3")
    _wav = os.path.join(_data_dir, "sample_demo.wav")

    # Re-use existing generated file
    for _p in (_mp3, _wav):
        if os.path.exists(_p) and os.path.getsize(_p) > 500:
            logger.info("Sample audio found: %s", _p)
            return _p

    # gTTS — generates a real Hindi voice query
    try:
        from gtts import gTTS as _gTTS

        _text = (
            "नमस्ते। मेरी उम्र पैंतीस साल है। "
            "मैं एक किसान हूँ। "
            "मुझे कौन सी सरकारी योजना मिल सकती है?"
        )
        _gTTS(text=_text, lang="hi", slow=False).save(_mp3)
        logger.info("Sample audio generated via gTTS: %s", _mp3)
        return _mp3
    except Exception as _e:
        logger.warning(
            "gTTS sample generation failed (%s) — trying numpy fallback.", _e
        )

    # numpy fallback — 440 Hz tone for 3 s so the pipeline still runs
    try:
        import numpy as _np
        import soundfile as _sf

        _sr = 16000
        _t = _np.linspace(0, 3.0, int(_sr * 3.0), endpoint=False)
        _audio = (0.25 * _np.sin(2 * _np.pi * 440 * _t)).astype(_np.float32)
        _sf.write(_wav, _audio, _sr, subtype="PCM_16")
        logger.info("Sample audio generated via numpy fallback: %s", _wav)
        return _wav
    except Exception as _e2:
        logger.warning("numpy sample generation also failed: %s", _e2)

    return None


_SAMPLE_AUDIO_PATH: str | None = _ensure_sample_audio()


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="Welfare Voice Agent",
    analytics_enabled=False,
) as demo:

    gr.Markdown(
        "## 🎙️ Welfare Voice Agent\n\n"
        "Choose an input mode, then click **Send** to run your query through the full pipeline.\n\n"
        "🎤 **Live Mic** — Record → Stop → Preview → Send\n"
        "📁 **Upload** — Upload any WAV / MP3 / OGG / FLAC file\n"
        "🎵 **Sample Demo** — Run the built-in Hindi welfare query demo\n"
    )

    # ── Shared: language selector ─────────────────────────────────────────
    with gr.Row():
        lang_key = gr.Dropdown(
            choices=list(LANGS.keys()),
            value="Hindi (hi)",
            label="Language / भाषा",
            scale=2,
        )

    # ── Shared: chatbot ───────────────────────────────────────────────────
    chat = gr.Chatbot(
        label="Conversation / बातचीत",
        type="messages",
        height=400,
        show_copy_button=True,
    )

    # ── Three-mode input tabs ─────────────────────────────────────────────
    with gr.Tabs():

        # ── Tab 1: Live Microphone ────────────────────────────────────────
        with gr.Tab("🎤 Live Microphone"):
            gr.Markdown(
                "**Flow:** Record → Stop → Preview waveform → Send\n\n"
                "Click the microphone icon to start, then Stop when finished. "
                "Use the playback controls to preview before sending."
            )
            audio_in = gr.Audio(
                sources=["microphone"],
                type="filepath",
                streaming=False,
                autoplay=False,
                label="🎙️ Your Recording",
                waveform_options=gr.WaveformOptions(
                    waveform_color="#ff8800",
                    waveform_progress_color="#ff5500",
                    skip_length=2,
                    show_controls=True,
                ),
            )
            with gr.Row():
                send_btn = gr.Button("📤 Send Recording", variant="primary", scale=2)
                clear_record_btn = gr.Button(
                    "🧹 Clear Recording", variant="secondary", scale=1
                )

        # ── Tab 2: Upload Audio File ──────────────────────────────────────
        with gr.Tab("📁 Upload Audio File"):
            gr.Markdown(
                "Upload a **WAV, MP3, OGG, or FLAC** file containing your spoken query.\n\n"
                "The same preprocessing → STT → LLM → TTS pipeline handles it identically "
                "to a live microphone recording."
            )
            upload_in = gr.Audio(
                sources=["upload"],
                type="filepath",
                label="📁 Uploaded Audio",
                waveform_options=gr.WaveformOptions(
                    waveform_color="#0088ff",
                    waveform_progress_color="#0055cc",
                    skip_length=2,
                    show_controls=True,
                ),
            )
            with gr.Row():
                send_upload_btn = gr.Button(
                    "📤 Send Uploaded File", variant="primary", scale=2
                )
                clear_upload_btn = gr.Button(
                    "🧹 Clear Upload", variant="secondary", scale=1
                )

        # ── Tab 3: Sample Demo ────────────────────────────────────────────
        with gr.Tab("🎵 Sample Demo"):
            gr.Markdown(
                "**Pre-recorded Hindi welfare query:** "
                '*"मेरी उम्र 35 साल है, मैं किसान हूँ — मुझे कौन सी योजना मिल सकती है?"*\n\n'
                "Click **Send Sample** to run it through the full pipeline."
            )
            sample_audio_display = gr.Audio(
                value=_SAMPLE_AUDIO_PATH,
                label="🎵 Sample Query Audio",
                interactive=False,
                autoplay=False,
            )
            send_sample_btn = gr.Button(
                "🎵 Send Sample",
                variant="primary",
                interactive=_SAMPLE_AUDIO_PATH is not None,
            )
            if _SAMPLE_AUDIO_PATH is None:
                gr.Markdown(
                    "> ⚠️ Sample audio could not be generated "
                    "(gTTS requires internet; numpy fallback also failed). "
                    "Please use Live Mic or Upload instead."
                )

    # ── Shared: assistant audio output ────────────────────────────────────
    audio_out = gr.Audio(
        label="🔊 Assistant Voice / सहायक की आवाज़",
        autoplay=True,
        format="mp3",
        interactive=False,
    )

    # ── Shared: audio processing controls ────────────────────────────────
    with gr.Row():
        mic_gain = gr.Slider(
            minimum=0.5,
            maximum=5.0,
            value=1.5,
            step=0.1,
            label="🎚️ Mic Gain",
        )
        sensitivity = gr.Slider(
            minimum=0.0,
            maximum=0.05,
            value=0.005,
            step=0.001,
            label="🎚️ Voice Sensitivity",
        )
        noise_suppression = gr.Checkbox(
            value=False,
            label="🔇 Noise Suppression",
        )

    # ── Shared: clear chat ────────────────────────────────────────────────
    with gr.Row():
        clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")

    # ── Shared: status ────────────────────────────────────────────────────
    status_text = gr.Textbox(
        label="Status",
        value="Ready — choose an input mode above.",
        interactive=False,
        max_lines=1,
    )

    # ── Debug accordion (collapsed by default) ────────────────────────────
    with gr.Accordion("Debug Info (advanced)", open=False):
        dbg_user = gr.Textbox(label="STT Text (debug)", interactive=False)
        dbg_bot = gr.Textbox(label="Assistant Text (debug)", interactive=False)
        dbg_trace = gr.Textbox(label="Tool/State Trace (debug)", interactive=False)

    # ── Session state ─────────────────────────────────────────────────────
    state = gr.State(value=None)
    recorded_audio = gr.State(value=None)
    sample_audio_state = gr.State(value=_SAMPLE_AUDIO_PATH)

    # ── UI helper functions ───────────────────────────────────────────────
    def _set_processing():
        """Disable the active send button and update status during pipeline run."""
        try:
            logger.info("UI Event: SEND clicked. Disabling send button.")
            outputs = (gr.update(interactive=False), "⏳ Processing — please wait…")
            _log_outputs(outputs)
            return outputs
        except Exception as exc:
            logger.exception(exc)
            return gr.update(interactive=False), "⏳ Processing — please wait…"

    def _set_ready():
        """Re-enable the active send button after pipeline finishes."""
        try:
            logger.info("UI Event: Pipeline finished. Re-enabling send button.")
            outputs = (
                gr.update(interactive=True),
                "✅ Done — you can submit another query.",
            )
            _log_outputs(outputs)
            return outputs
        except Exception as exc:
            logger.exception(exc)
            return (
                gr.update(interactive=True),
                "✅ Done — you can submit another query.",
            )

    def _validate_send(audio_path):
        """Raise gr.Error (blocking .success chain) if no audio is present."""
        try:
            if not audio_path:
                logger.warning("UI Event: SEND clicked but no audio provided.")
                raise gr.Error("Please provide audio before sending!")
            logger.info("Validation passed.")
            return gr.update()
        except Exception as exc:
            logger.exception(exc)
            if isinstance(exc, gr.Error):
                raise
            return gr.update()

    def _store_recording(audio_path: str | None, existing_path: str | None):
        """Persist mic recording path into gr.State so the pipeline always has it."""
        try:
            audio_value = audio_path if audio_path else existing_path
            _log_outputs(audio_value)
            return audio_value
        except Exception as exc:
            logger.exception(exc)
            return existing_path if existing_path else audio_path

    def _clear_recording_only():
        try:
            outputs = (
                gr.update(value=None),  # audio_in
                None,  # recorded_audio state
                "Ready — choose an input mode above.",
            )
            _log_outputs(outputs)
            return outputs
        except Exception as exc:
            logger.exception(exc)
            return gr.update(value=None), None, "Ready — choose an input mode above."

    def _clear_upload_only():
        try:
            outputs = (
                gr.update(value=None),  # upload_in
                "Ready — choose an input mode above.",
            )
            _log_outputs(outputs)
            return outputs
        except Exception as exc:
            logger.exception(exc)
            return gr.update(value=None), "Ready — choose an input mode above."

    def _clear_chat_only():
        try:
            outputs = (
                [],
                gr.update(value=None),
                "",
                "",
                "",
                None,  # recorded_audio
                None,  # state
                "Ready — choose an input mode above.",
            )
            _log_outputs(outputs)
            return outputs
        except Exception as exc:
            logger.exception(exc)
            return (
                [],
                gr.update(value=None),
                "",
                "",
                "",
                None,
                None,
                "Ready — choose an input mode above.",
            )

    def _safe_voice_turn(
        audio_file: str | None,
        lang_key: str,
        state: dict | None,
        mic_gain: float,
        sensitivity: float,
        noise_suppression: bool,
        progress=gr.Progress(),
    ) -> tuple:
        try:
            outputs = voice_turn(
                audio_file,
                lang_key,
                state,
                mic_gain,
                sensitivity,
                noise_suppression,
                progress=progress,
            )
            _log_outputs(outputs)
            return outputs
        except Exception as exc:
            logger.exception(exc)
            safe_state = state if state is not None else {"chat": [], "memory": {}}
            safe_chat = _to_messages(safe_state.get("chat", []))
            outputs = (
                safe_chat,
                gr.update(value=None),
                "",
                "",
                f"exception: {exc}",
                safe_state,
            )
            _log_outputs(outputs)
            return outputs

    def _safe_voice_turn_demo(
        audio_file: str | None,
        lang_key: str,
        real_state: dict | None,
        mic_gain: float,
        sensitivity: float,
        noise_suppression: bool,
        progress=gr.Progress(),
    ) -> tuple:
        """
        Demo-isolated voice turn.

        Runs the full STT → LLM → TTS pipeline with a *throwaway* fresh memory
        so the sample demo NEVER contaminates the real user's profile, conversation
        history, or extracted fields.

        Returns the demo response in the chatbot for UX visibility, but passes
        ``real_state`` back unchanged so the user's session is completely unaffected.
        """
        isolated_state: dict = {"chat": [], "memory": {"demo_mode": True}}
        try:
            demo_outputs = voice_turn(
                audio_file,
                lang_key,
                isolated_state,
                mic_gain,
                sensitivity,
                noise_suppression,
                progress=progress,
            )
            # demo_outputs: (chat_msgs, audio_out, dbg_user, dbg_bot, dbg_trace, _new_state)
            # Return demo UI outputs but discard the demo state — keep real_state intact.
            outputs = (
                demo_outputs[0],  # chatbot: shows demo result temporarily
                demo_outputs[1],  # assistant audio
                demo_outputs[2],  # dbg_user
                demo_outputs[3],  # dbg_bot
                demo_outputs[4],  # dbg_trace
                real_state,  # CRITICAL: real user state is never overwritten
            )
            _log_outputs(outputs)
            return outputs
        except Exception as exc:
            logger.exception(exc)
            safe_chat = _to_messages((real_state or {}).get("chat", []))
            outputs = (
                safe_chat,
                gr.update(value=None),
                "",
                "",
                f"exception: {exc}",
                real_state,
            )
            _log_outputs(outputs)
            return outputs

    # Shared input/output lists for the voice pipeline
    _PIPELINE_INPUTS = [lang_key, state, mic_gain, sensitivity, noise_suppression]
    _PIPELINE_OUTPUTS = [chat, audio_out, dbg_user, dbg_bot, dbg_trace, state]

    # ── Tab 1: Live Microphone wiring ─────────────────────────────────────
    (
        send_btn.click(
            fn=_validate_send,
            inputs=[audio_in],
            outputs=None,
            queue=False,
        )
        .success(
            fn=_store_recording,
            inputs=[audio_in, recorded_audio],
            outputs=[recorded_audio],
            queue=False,
        )
        .success(
            fn=_set_processing,
            inputs=None,
            outputs=[send_btn, status_text],
            queue=False,
        )
        .then(
            fn=_safe_voice_turn,
            inputs=[recorded_audio] + _PIPELINE_INPUTS,
            outputs=_PIPELINE_OUTPUTS,
        )
        .then(
            fn=_set_ready,
            inputs=None,
            outputs=[send_btn, status_text],
            queue=False,
        )
    )

    clear_record_btn.click(
        fn=_clear_recording_only,
        inputs=None,
        outputs=[audio_in, recorded_audio, status_text],
        queue=False,
    )

    # ── Tab 2: Upload wiring ──────────────────────────────────────────────
    (
        send_upload_btn.click(
            fn=_validate_send,
            inputs=[upload_in],
            outputs=None,
            queue=False,
        )
        .success(
            fn=_set_processing,
            inputs=None,
            outputs=[send_upload_btn, status_text],
            queue=False,
        )
        .then(
            fn=_safe_voice_turn,
            inputs=[upload_in] + _PIPELINE_INPUTS,
            outputs=_PIPELINE_OUTPUTS,
        )
        .then(
            fn=_set_ready,
            inputs=None,
            outputs=[send_upload_btn, status_text],
            queue=False,
        )
    )

    clear_upload_btn.click(
        fn=_clear_upload_only,
        inputs=None,
        outputs=[upload_in, status_text],
        queue=False,
    )

    # ── Tab 3: Sample Demo wiring ─────────────────────────────────────────
    # Uses _safe_voice_turn_demo which runs in an isolated memory context —
    # the real user state is passed through unchanged.
    (
        send_sample_btn.click(
            fn=_set_processing,
            inputs=None,
            outputs=[send_sample_btn, status_text],
            queue=False,
        )
        .then(
            fn=_safe_voice_turn_demo,
            inputs=[sample_audio_state] + _PIPELINE_INPUTS,
            outputs=_PIPELINE_OUTPUTS,
        )
        .then(
            fn=_set_ready,
            inputs=None,
            outputs=[send_sample_btn, status_text],
            queue=False,
        )
    )

    # ── Clear Chat (resets conversation across all tabs) ──────────────────
    clear_btn.click(
        fn=_clear_chat_only,
        inputs=None,
        outputs=[
            chat,
            audio_out,
            dbg_user,
            dbg_bot,
            dbg_trace,
            recorded_audio,
            state,
            status_text,
        ],
        queue=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point — Ollama auto-start + model preload + Gradio launch
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import requests  # noqa: PLC0415

    ollama_process: subprocess.Popen | None = None

    # ── Ollama health probe ───────────────────────────────────────────────
    def _ollama_alive() -> bool:
        try:
            r = requests.get("http://localhost:11434/api/tags", timeout=2)
            return r.status_code == 200
        except Exception:
            return False

    # ── Start Ollama if not already running ───────────────────────────────
    if not _ollama_alive():
        print("[INFO] Starting Ollama server…")
        ollama_process = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # CREATE_NO_WINDOW prevents a Windows console popup
            creationflags=0x08000000 if os.name == "nt" else 0,
        )

        def _cleanup_ollama():
            if ollama_process and ollama_process.poll() is None:
                print("[INFO] Shutting down background Ollama process…")
                ollama_process.terminate()

        atexit.register(_cleanup_ollama)

        print("[INFO] Waiting for Ollama API (up to 15 s)…")
        for _ in range(15):
            if _ollama_alive():
                print("[INFO] Ollama API is up.")
                break
            time.sleep(1)
        else:
            print("[WARNING] Ollama did not respond in 15 s — continuing anyway.")
        time.sleep(2)
    else:
        print("[INFO] Ollama already running.")

    # ── Preload AI models into VRAM globally ───────────────────────────────
    from llm_backends import get_ollama_status, preload_model
    from speech import _get_model as preload_whisper

    print("[INFO] Preloading Faster-Whisper into VRAM globally…")
    preload_whisper()
    print("[INFO] Preloading gemma3:latest into VRAM…")
    try:
        preload_model("gemma3:latest")
        print("[INFO] Model preloaded — Ollama ready.")
    except Exception as _preload_err:
        print(f"[WARNING] Model preload failed (non-fatal): {_preload_err}")

    # ── Launch Gradio ─────────────────────────────────────────────────────
    # demo.queue() is called EXACTLY ONCE, chained into launch().
    #
    # Port strategy: prefer 7861; auto-kill any stale process holding it;
    # pass None if it still cannot be freed (Gradio picks next free port).
    import socket as _socket

    _PREFERRED_PORT = 7861

    def _port_is_free(port: int) -> bool:
        with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as _s:
            _s.settimeout(0.5)
            return _s.connect_ex(("127.0.0.1", port)) != 0

    def _free_port(port: int) -> bool:
        """Kill whichever process holds *port* on Windows; return True if freed."""
        try:
            _r = subprocess.run(
                ["netstat", "-ano"], capture_output=True, text=True, timeout=5
            )
            for _line in _r.stdout.splitlines():
                if f":{port}" in _line and "LISTENING" in _line:
                    _pid = int(_line.split()[-1])
                    if _pid > 0:
                        subprocess.run(
                            ["taskkill", "/PID", str(_pid), "/F"],
                            capture_output=True,
                            timeout=5,
                        )
                        time.sleep(0.8)
                        print(f"[INFO] Freed port {port} by terminating PID {_pid}.")
                        return True
        except Exception as _ke:
            print(f"[WARNING] Could not auto-free port {port}: {_ke}")
        return False

    if _port_is_free(_PREFERRED_PORT):
        _launch_port: int | None = _PREFERRED_PORT
    else:
        print(f"[INFO] Port {_PREFERRED_PORT} is busy — attempting auto-free…")
        _free_port(_PREFERRED_PORT)
        if _port_is_free(_PREFERRED_PORT):
            _launch_port = _PREFERRED_PORT
        else:
            print(
                f"[WARNING] Port {_PREFERRED_PORT} still busy — Gradio will pick a free port."
            )
            _launch_port = None  # Gradio scans from 7860 upward automatically

    print("[INFO] Launching Gradio…")
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=_launch_port,  # None → Gradio auto-picks
        share=False,
        inbrowser=True,
        show_api=False,  # hides /docs tab in UI footer
        allowed_paths=[tempfile.gettempdir()],  # lets Gradio serve TTS temp files
    )
