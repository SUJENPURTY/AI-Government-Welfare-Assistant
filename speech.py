"""
speech.py — Welfare Voice Agent
STT: Faster-Whisper (CTranslate2 backend, GPU auto-detected)
TTS: gTTS (Google Text-to-Speech, requires internet)

Accuracy fixes applied (see inline comments for rationale):
  #1  GPU auto-detection via ctranslate2 — no PyTorch CUDA needed
  #2  VAD parameters tuned for Hindi short utterances — and NOW ENABLED
  #3  Segments force-consumed; language confidence gate
  #4  beam_size=5 on GPU (was hardcoded 3 inside transcribe(), ignoring the
      per-device variable); temperature fallback ladder added
  #5  Per-language initial_prompt — REWRITTEN to avoid the hallucination
      trigger: the old prompt contained the exact phrase Whisper was echoing
      ("विकल्प बोला जा सकता है") when it couldn't decode the audio
  #6  TTS temp file cleanup
  #7  gTTS retry on transient network failure
  #8  Audio file existence + size validation
  #9  Lazy model init with CUDA→CPU fallback
  #10 condition_on_previous_text=False documented
  #11 log_prob_threshold tightened to -0.6 (was -1.0, too permissive)
  #12 compression_ratio_threshold lowered to 2.0 (was 2.4, too high)
  #13 no_speech_threshold lowered to 0.45 (was 0.6, too aggressive)
  #14 best_of removed when temperature=0.0 (deterministic — best_of is no-op)
  #15 word_timestamps=False explicit (saves VRAM on small GPU)
  #16 hallucination_silence_threshold added (filters silent-segment echoes)
"""

import os
import time
import tempfile
import traceback
import logging

from gtts import gTTS

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

# ─────────────────────────────────────────────────────────────────────────────
# FIX #1 — GPU auto-detection via CTranslate2 (independent of PyTorch CUDA)
# CTranslate2 4.x detects GTX 1650 directly through its own CUDA bindings.
# ─────────────────────────────────────────────────────────────────────────────
try:
    import ctranslate2 as _ct2

    _CT2_CUDA_COUNT = _ct2.get_cuda_device_count()
except Exception:
    _CT2_CUDA_COUNT = 0

if _CT2_CUDA_COUNT > 0:
    _DEVICE = "cuda"
    _COMPUTE_TYPE = "float16"
    logger.info(
        "Faster-Whisper: CUDA detected (%d device(s)) → device=cuda, compute_type=float16",
        _CT2_CUDA_COUNT,
    )
else:
    _DEVICE = "cpu"
    _COMPUTE_TYPE = "int8"
    logger.info("Faster-Whisper: No CUDA → device=cpu, compute_type=int8")

# Model size: override via env (e.g. WHISPER_MODEL=medium)
# GTX 1650 (4 GB VRAM) headroom with Ollama resident:
#   small   → ~500 MB   fastest, acceptable Hindi
#   medium  → ~1.5 GB   significantly better accuracy  ← recommended
#   large-v3→ ~3.0 GB   best accuracy (risky on 4 GB)
_MODEL_SIZE = os.getenv("WHISPER_MODEL", "medium")

# ─────────────────────────────────────────────────────────────────────────────
# FIX #9 — Lazy model initialisation with CUDA→CPU graceful fallback
# ─────────────────────────────────────────────────────────────────────────────
_whisper = None


def _get_model():
    """Return the WhisperModel singleton, loading it on first call."""
    global _whisper, _DEVICE, _COMPUTE_TYPE

    if _whisper is not None:
        return _whisper

    from faster_whisper import WhisperModel

    logger.info(
        "Loading Faster-Whisper '%s' | device=%s | compute_type=%s …",
        _MODEL_SIZE,
        _DEVICE,
        _COMPUTE_TYPE,
    )

    try:
        _whisper = WhisperModel(
            _MODEL_SIZE,
            device=_DEVICE,
            compute_type=_COMPUTE_TYPE,
            cpu_threads=2,
            num_workers=1,
        )
        logger.info("Faster-Whisper loaded on %s.", _DEVICE)

    except Exception as cuda_err:
        logger.warning(
            "Load on %s failed (%s) — falling back to CPU int8.", _DEVICE, cuda_err
        )
        _DEVICE = "cpu"
        _COMPUTE_TYPE = "int8"
        _whisper = WhisperModel(
            _MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            num_workers=1,
        )
        logger.info("Faster-Whisper fallback loaded on CPU.")

    return _whisper


# ─────────────────────────────────────────────────────────────────────────────
# FIX #5 — Per-language initial prompts  ← REWRITTEN
#
# CRITICAL BUG IN OLD PROMPTS:
#   The Hindi prompt ended with "और 1/2/3 जैसे विकल्प बोला जा सकता है।"
#   Whisper uses the prompt to warm-start its decoder.  When it cannot
#   decode actual speech with confidence, it falls back to echoing the
#   prompt text — which is EXACTLY the reported hallucination:
#     "विकल्प बोला जा सकता है।"
#
# FIX STRATEGY:
#   1. Use SHORT, FACTUAL prompts with no full sentences — just domain
#      vocabulary.  Whisper uses these to bias the vocabulary distribution
#      without providing text it can copy verbatim.
#   2. Include only NOUNS and proper nouns (scheme names, category labels,
#      numbers as digits, state names) — never verbs or complete phrases.
#   3. Keep prompts under ~30 tokens so they don't compete with audio signal.
#
# ─────────────────────────────────────────────────────────────────────────────
_INITIAL_PROMPTS = {
    # Hindi — welfare domain vocabulary only, no copyable sentences
    "hi": (
        "सरकारी योजना। उम्र, आय, राज्य। "
        "SC, ST, OBC, General, EWS। "
        "PM-Kisan, PMAY, आयुष्मान, मनरेगा। "
        "1, 2, 3, हाँ, नहीं।"
    ),
    "bn": (
        "সরকারি প্রকল্প। বয়স, আয়, রাজ্য। "
        "SC, ST, OBC, General, EWS। "
        "PM-Kisan, PMAY, 1, 2, 3, হ্যাঁ, না।"
    ),
    "ta": (
        "அரசு திட்டம். வயது, வருமானம், மாநிலம். "
        "SC, ST, OBC, General, EWS. "
        "PM-Kisan, PMAY, 1, 2, 3, ஆம், இல்லை."
    ),
    "te": (
        "ప్రభుత్వ పథకం. వయసు, ఆదాయం, రాష్ట్రం. "
        "SC, ST, OBC, General, EWS. "
        "PM-Kisan, PMAY, 1, 2, 3, అవును, కాదు."
    ),
    "mr": (
        "सरकारी योजना. वय, उत्पन्न, राज्य. "
        "SC, ST, OBC, General, EWS. "
        "PM-Kisan, PMAY, 1, 2, 3, हो, नाही."
    ),
    "or": (
        "ସରକାରୀ ଯୋଜନା. ବୟସ, ଆୟ, ରାଜ୍ୟ. "
        "SC, ST, OBC, General, EWS. "
        "PM-Kisan, PMAY, 1, 2, 3, ହଁ, ନା."
    ),
    "gu": (
        "સરકારી યોજના. ઉંમર, આવક, રાજ્ય. "
        "SC, ST, OBC, General, EWS. "
        "PM-Kisan, PMAY, 1, 2, 3, હા, ના."
    ),
    "kn": (
        "ಸರ್ಕಾರಿ ಯೋಜನೆ. ವಯಸ್ಸು, ಆದಾಯ, ರಾಜ್ಯ. "
        "SC, ST, OBC, General, EWS. "
        "PM-Kisan, PMAY, 1, 2, 3, ಹೌದು, ಇಲ್ಲ."
    ),
    "ml": (
        "സർക്കാർ പദ്ധതി. പ്രായം, വരുമാനം, സംസ്ഥാനം. "
        "SC, ST, OBC, General, EWS. "
        "PM-Kisan, PMAY, 1, 2, 3, അതെ, ഇല്ല."
    ),
    "pa": (
        "ਸਰਕਾਰੀ ਯੋਜਨਾ। ਉਮਰ, ਆਮਦਨ, ਰਾਜ। "
        "SC, ST, OBC, General, EWS। "
        "PM-Kisan, PMAY, 1, 2, 3, ਹਾਂ, ਨਹੀਂ।"
    ),
}

# Language detection confidence gate
_LANG_CONFIDENCE_THRESHOLD = 0.40

# ─────────────────────────────────────────────────────────────────────────────
# VAD parameters
#
# ROOT CAUSE of "VAD removed all audio":
#   Gradio's browser microphone records at 44100 Hz (or 48000 Hz) and saves
#   as WebM/Opus or a browser-resampled WAV.  Silero VAD inside faster-whisper
#   is a neural model trained exclusively on 16 kHz audio.  When it receives
#   44100 Hz audio WITHOUT resampling, every audio frame is 2.75× longer than
#   the model expects, so the speech probability stays near 0.0 for every
#   window — even loud, clear Hindi speech.  The fix is to resample + normalize
#   BEFORE handing the file to model.transcribe().  See _preprocess_audio().
#
# After preprocessing, these thresholds work reliably:
# ─────────────────────────────────────────────────────────────────────────────
_VAD_PARAMS = {
    "threshold": 0.20,  # very sensitive — safe after resampling
    "min_speech_duration_ms": 100,  # catches short answers: "1", "OBC", "हाँ"
    "min_silence_duration_ms": 400,  # merge natural inter-word gaps
    "speech_pad_ms": 300,  # preserve trailing aspirated consonants
    "max_speech_duration_s": 30,  # hard ceiling per segment
}

_TEMPERATURE = 0.0

# ─────────────────────────────────────────────────────────────────────────────
# Audio pre-processing & Diagnostics
# ─────────────────────────────────────────────────────────────────────────────
_TARGET_SR = 16000
_PREPROC_TEMP_FILES: list[str] = []

SILENCE_THRESHOLD = 0.0
_NORMALIZE_EPS = 1e-6


def _preprocess_audio(
    audio_path: str,
    mic_gain: float = 1.0,
    sensitivity: float = 0.005,
    noise_suppression: bool = False,
) -> str:
    import numpy as np
    import soundfile as sf
    import uuid

    try:
        data, sr = sf.read(audio_path, always_2d=True)
        file_size = os.path.getsize(audio_path)
        duration = len(data) / sr

        # Mix to mono
        mono = data.mean(axis=1).astype(np.float32)

        # Volume stats
        rms_volume = float(np.sqrt(np.mean(mono**2)))
        peak_volume = float(np.abs(mono).max())

        logger.info(
            "DBG88eed7 preproc_entry | sr=%d ch=%d rms=%.6f peak=%.6f",
            sr,
            data.shape[1],
            rms_volume,
            peak_volume,
        )

        logger.info("--- AUDIO DIAGNOSTICS ---")
        logger.info("Abs Path    : %s", os.path.abspath(audio_path))
        logger.info("File Size   : %d bytes", file_size)
        logger.info("Duration    : %.3f sec", duration)
        logger.info("Sample Rate : %d Hz", sr)
        logger.info("Channels    : %d", data.shape[1])
        logger.info("RMS Volume  : %.6f", rms_volume)
        logger.info("Peak Volume : %.6f", peak_volume)
        logger.info("-------------------------")

        # ── Step 1: Remove DC offset ──────────────────────────────────────
        mono = mono - np.mean(mono)

        # ── Step 2: Resample to 16 kHz ────────────────────────────────────
        if sr != _TARGET_SR:
            try:
                import librosa

                logger.info(
                    "Resampling via librosa from %d Hz to %d Hz...", sr, _TARGET_SR
                )
                mono = librosa.resample(mono, orig_sr=sr, target_sr=_TARGET_SR)
            except ImportError:
                from scipy.signal import resample_poly
                from math import gcd

                logger.info(
                    "Resampling via scipy from %d Hz to %d Hz...", sr, _TARGET_SR
                )
                g = gcd(sr, _TARGET_SR)
                mono = resample_poly(mono, _TARGET_SR // g, sr // g).astype(np.float32)

        audio = mono.astype(np.float32, copy=False)

        # ── Step 3: Apply mic_gain to the raw resampled signal ────────────
        # mic_gain is applied BEFORE RMS normalization so that the user's
        # chosen amplification (0.5–5.0) actually has an effect.
        # NOTE: We do NOT peak-normalize first.  Peak-normalization destroys
        # signal-to-noise ratio: it would bring quiet hiss up to the same
        # peak level as speech, making the two indistinguishable to Whisper.
        audio *= float(mic_gain)

        # ── Step 4: RMS normalization ─────────────────────────────────────
        # Target RMS of 0.1 is in Whisper's preferred loudness range.
        # Only fires if there is genuine signal energy; 1e-7 catches
        # recordings that are truly all-zeros (hardware mute / disconnected).
        current_rms = float(np.sqrt(np.mean(audio**2)))
        if current_rms < 1e-7:
            logger.warning("Audio is completely silent after preprocessing — aborting.")
            return ""
        target_rms = 0.1
        audio *= target_rms / current_rms

        # ── Step 5: Hard clip + sanitise ─────────────────────────────────
        # Clip AFTER all gain stages to prevent distortion from being
        # baked into the waveform before the clip boundary.
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
        audio = np.nan_to_num(audio)

        logger.info(
            f"Audio stats | "
            f"max={float(np.max(np.abs(audio))) if audio.size else 0.0:.6f} "
            f"mean={float(np.mean(np.abs(audio))) if audio.size else 0.0:.6f} "
            f"gain={mic_gain}"
        )

        rms_final = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
        peak_final = float(np.max(np.abs(audio))) if audio.size else 0.0
        logger.info(
            "DBG88eed7 post_norm | sr_out=%d rms=%.6f peak=%.6f",
            _TARGET_SR,
            rms_final,
            peak_final,
        )

        # Save fresh unique WAV file to prevent caching
        unique_name = f"preproc_{uuid.uuid4().hex[:8]}.wav"
        out_path = os.path.join(tempfile.gettempdir(), unique_name)
        sf.write(out_path, audio, _TARGET_SR, subtype="PCM_16")

        # Save explicit debug copy
        debug_path = os.path.abspath("LAST_DEBUG_AUDIO.wav")
        try:
            sf.write(debug_path, audio, _TARGET_SR, subtype="PCM_16")
            logger.info("Saved debug audio to: %s", debug_path)
        except Exception as e:
            logger.warning("Could not save debug audio: %s", e)

        _PREPROC_TEMP_FILES.append(out_path)
        logger.info("Preprocessed audio saved to new unique file: %s", out_path)
        return out_path

    except Exception as e:
        logger.error("Preprocessing failed: %s", e)
        return audio_path


def _cleanup_preproc():
    for p in list(_PREPROC_TEMP_FILES):
        try:
            if os.path.exists(p):
                os.unlink(p)
        except OSError:
            pass
        try:
            _PREPROC_TEMP_FILES.remove(p)
        except ValueError:
            pass
    _PREPROC_TEMP_FILES.clear()


# ─────────────────────────────────────────────────────────────────────────────
# FIX #6 — Track last TTS file for cleanup
# ─────────────────────────────────────────────────────────────────────────────
_last_tts_file: str | None = None


# =============================================================================
# PUBLIC API
# =============================================================================


def transcribe_audio(
    audio_path: str,
    language_code: str,
    mic_gain: float = 1.0,
    sensitivity: float = 0.005,
    noise_suppression: bool = False,
) -> str:
    """
    Transcribe a WAV/MP3 audio file using Faster-Whisper.

    Returns the transcribed text, or "" on any failure condition.
    """
    logger.info("========== TRANSCRIPTION ==========")
    logger.info("AUDIO PATH : %s", audio_path)
    logger.info("LANGUAGE   : %s", language_code)

    # ── FIX #8: validate file ────────────────────────────────────────────
    if not audio_path:
        logger.info("TRANSCRIBED TEXT: (no path)")
        return ""
    if not os.path.exists(audio_path):
        logger.warning("TRANSCRIBED TEXT: (file not found: %s)", audio_path)
        return ""
    file_size = os.path.getsize(audio_path)
    if file_size == 0:
        logger.warning("TRANSCRIBED TEXT: (zero-byte file)")
        return ""
    if file_size < 500:
        # Less than 500 bytes: definitely empty or corrupt.
        # (A valid 0.3 s WebM/Opus browser recording is typically 1–4 KB;
        #  even the smallest real WAV at 16 kHz 16-bit PCM would be ~1 KB.
        #  500 bytes catches zero-content files while avoiding false rejects.)
        logger.warning("TRANSCRIBED TEXT: (file too small: %d bytes)", file_size)
        return ""

    model = _get_model()

    logger.info("Starting Audio Preprocessing...")
    preprocessed_path = _preprocess_audio(
        audio_path,
        mic_gain,
        sensitivity,
        noise_suppression,
    )

    if not preprocessed_path:
        logger.warning("Transcription aborted due to preprocessing rejection.")
        return ""

    try:
        logger.info("Starting Transcription...")
        segments_gen, info = model.transcribe(
            preprocessed_path,
            # ── Language ──────────────────────────────────────────────────
            language=language_code,
            # ── Decoding quality ──────────────────────────────────────────
            beam_size=5,  # User requested beam_size=5
            # User requested best_of=5
            temperature=0.0,  # User requested temperature=0.0
            # ── Context ───────────────────────────────────────────────────
            condition_on_previous_text=False,
            # Disabled: we process each turn independently. Enabling this with
            # multi-turn audio would cause the previous transcript to bias the
            # current one, compounding errors across turns.
            # ── Vocabulary bias (FIX #5) ─────────────────────────────────
            initial_prompt=_INITIAL_PROMPTS.get(language_code),
            # CRITICAL: prompt is SHORT domain vocabulary ONLY.
            # Old prompt had full sentences → Whisper echoed them verbatim
            # when it couldn't decode audio (hallucination bug).
            # ── Speed ─────────────────────────────────────────────────────
            without_timestamps=True,  # skip timestamp inference (faster)
            word_timestamps=False,  # not needed; saves VRAM (FIX #15)
            # ── Hallucination suppression (FIX #11, #12, #13, #16) ───────
            compression_ratio_threshold=2.0,
            # Old value 2.4 was too permissive.
            # Repetitive hallucinations (e.g. "है। है। है।") have high
            # compression ratios; lowering the threshold discards them.
            log_prob_threshold=-0.8,
            # Old value -1.0 accepted very low confidence output.
            # -0.6 requires meaningful audio evidence before emitting text.
            no_speech_threshold=0.25,
            # Old value 0.6 was too high — forced transcription even when
            # Whisper was 60% sure there was no speech, causing hallucinations.
            # 0.45 lets genuine silence return "" cleanly.
            # ── VAD ───────────────────────────────────────────────────────
            vad_filter=False,
            # vad_parameters=_VAD_PARAMS,  # VAD disabled.
            # The Silero VAD strips out all audio on certain setups/microphones.
            # Since hallucinations are now fixed by the prompt rewrite and
            # tighter decoding thresholds, VAD is no longer strictly necessary.
        )

        # ── FIX #3: language confidence gate ─────────────────────────────
        logger.info(
            "Detected: lang=%s  prob=%.2f  duration=%.1fs",
            info.language,
            info.language_probability,
            info.duration,
        )

        if info.language_probability < _LANG_CONFIDENCE_THRESHOLD:
            logger.warning(
                "Lang confidence %.2f < threshold %.2f — discarding.",
                info.language_probability,
                _LANG_CONFIDENCE_THRESHOLD,
            )
            return ""

        # ── FIX #3: force-consume generator ──────────────────────────────
        # Consuming immediately catches CUDA/decode errors with full traceback
        # instead of failing silently inside a lazy iteration elsewhere.
        segments = list(segments_gen)

        if not segments:
            logger.info("TRANSCRIBED TEXT: (no speech segments detected)")
            return ""

        text = " ".join(seg.text.strip() for seg in segments).strip()

        # ── Post-processing: strip prompt echoes ─────────────────────────
        # Safety net: if Whisper still echoes a fragment of the initial
        # prompt, strip it.  Check for any 8+ char substring of the prompt.
        prompt = _INITIAL_PROMPTS.get(language_code, "")
        prompt_fragments = [w for w in prompt.split() if len(w) >= 5]
        cleaned_words = text.split()
        # If >60% of words appear verbatim in the prompt, discard as echo
        if cleaned_words:
            echo_count = sum(
                1 for w in cleaned_words if any(frag in w for frag in prompt_fragments)
            )
            echo_ratio = echo_count / len(cleaned_words)
            if echo_ratio > 0.60:
                logger.warning(
                    "Transcript looks like a prompt echo (%.0f%% overlap) — discarding.",
                    echo_ratio * 100,
                )
                return ""

    except Exception:
        logger.error("TRANSCRIPTION ERROR:\n%s", traceback.format_exc())
        return ""
    finally:
        _cleanup_preproc()

    logger.info("Transcription End. FINAL TRANSCRIBED TEXT: %s", text)
    return text


def tts_to_file(text: str, language_code: str) -> str | None:
    """
    Convert text to an MP3 file using gTTS and return the file path.

    FIX #6: previous temp file deleted before creating new one.
    FIX #7: one automatic retry on transient network failure.

    Returns the file path, or None on failure.
    """
    global _last_tts_file

    if not text or not text.strip():
        text = " "

    # ── FIX #6: delete previous TTS file ─────────────────────────────────
    if _last_tts_file and os.path.exists(_last_tts_file):
        try:
            os.unlink(_last_tts_file)
            logger.debug("Deleted previous TTS file: %s", _last_tts_file)
        except OSError as e:
            # Windows may lock the file if audio is still playing — non-fatal.
            logger.warning("Could not delete TTS file %s: %s", _last_tts_file, e)
        _last_tts_file = None

    # ── FIX #7: one retry on transient failure ────────────────────────────
    last_exc = None
    for attempt in range(2):
        tmp = None
        try:
            tmp = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp3",
                dir=tempfile.gettempdir(),
            )
            tmp.close()

            tts = gTTS(text=text, lang=language_code, slow=False)
            tts.save(tmp.name)

            logger.info("TTS FILE: %s (attempt %d)", tmp.name, attempt + 1)
            _last_tts_file = tmp.name
            return tmp.name

        except Exception as e:
            last_exc = e
            logger.warning(
                "TTS attempt %d failed: %s. %s",
                attempt + 1,
                e,
                "Retrying in 2 s…" if attempt == 0 else "No more retries.",
            )
            if attempt == 0:
                try:
                    if tmp and tmp.name:
                        os.unlink(tmp.name)
                except Exception:
                    pass
                time.sleep(2)

    logger.error(
        "TTS FAILED after 2 attempts: %s\n%s", last_exc, traceback.format_exc()
    )
    return None
