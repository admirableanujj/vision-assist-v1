import asyncio
import os
import tempfile
import logging
import ollama
import io
from typing import Optional
import langsmith as ls
from app.core.tracing import trace

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException, Depends, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from gtts import gTTS
from openai import OpenAI

from app.engines.ml.query_classifier import QueryClassifier
from app.core.database import SessionLocal
from app.core.security import get_current_user, decode_token_optional


logger = logging.getLogger("audio_routes")
router = APIRouter(tags=["Audio & Voice Reasoning"])

# Determine selected provider from environment (options: "faster-whisper", "whisper", "openai")
STT_PROVIDER = os.getenv("STT_PROVIDER", "faster-whisper").lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Initialize the selected speech engine
audio_model = None
openai_client = None

try:
    if STT_PROVIDER == "faster-whisper":
        from faster_whisper import WhisperModel
        audio_model = WhisperModel("tiny", device="cpu", compute_type="int8")
        logger.info("Loaded Faster-Whisper speech engine.")
        
    elif STT_PROVIDER == "whisper":
        import whisper
        audio_model = whisper.load_model("base")
        logger.info("Loaded original OpenAI Whisper speech engine.")
        
    elif STT_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY environment variable is missing.")
        openai_client = OpenAI(api_key=OPENAI_API_KEY)
        logger.info("Initialized OpenAI Cloud Audio API engine.")
    else:
        logger.warning(f"Unknown STT_PROVIDER '{STT_PROVIDER}', defaulting to offline fallback.")
        
except Exception as e:
    logger.error(f"Failed to initialize STT provider '{STT_PROVIDER}': {e}")
    audio_model = None
    openai_client = None
    
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "vision_assist_llm_local")
ollama_client = ollama.Client(host=f"http://{OLLAMA_HOST}:11434")
query_classifier = QueryClassifier(ollama_client, model_name="llama3")

@trace("speech_to_text", "tool")
async def transcribe_audio_file(file_path: str) -> str:
    """Dispatches audio transcription to the configured STT provider."""
    if STT_PROVIDER == "faster-whisper" and audio_model:
        segments, _ = audio_model.transcribe(file_path, beam_size=5)
        return " ".join([segment.text for segment in segments]).strip()

    elif STT_PROVIDER == "whisper" and audio_model:
        result = audio_model.transcribe(file_path)
        return result.get("text", "").strip()

    elif STT_PROVIDER == "openai" and openai_client:
        with open(file_path, "rb") as audio_file:
            transcript_obj = openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file
            )
            return transcript_obj.text.strip()
            
    raise RuntimeError(f"Active STT provider '{STT_PROVIDER}' is uninitialized or unavailable.")

@trace("voice_lookup", "tool")
def _run_voice_lookup(owner_id: int, query: str, transcript: str) -> Optional[dict]:
    """
    Push-to-Talk -> Qdrant zone_cameras_embeddings (see engines/ml/voice_lookup.py).
    Registered item (Postgres items) -> search by its stored embedding;
    otherwise -> search by YOLO label. None if Postgres/Qdrant are unavailable.
    """
    from app.engines.ml.voice_lookup import lookup
    db = SessionLocal()
    try:
        return lookup(db, owner_id, query, transcript=transcript)
    except Exception as e:
        logger.error(f"Voice lookup failed for '{query}': {e}")
        return None
    finally:
        db.close()


def _lookup_target(intent: str, payload, transcript: str) -> str:
    """The classifier's extracted target for 'locate', else the raw transcript."""
    if intent == "locate" and isinstance(payload, str) and payload.strip():
        return payload.strip()
    return transcript

@trace("ollama_general_chat", "llm")
def _general_chat(transcript: str) -> str:
    res = ollama_client.chat(model='llama3', messages=[{'role': 'user', 'content': transcript}])
    return res['message']['content'].strip()

@router.websocket("/ws/audio")
async def audio_websocket(websocket: WebSocket):
    #Extract token directly from query parameters for WebSocket authentication
    token = websocket.query_params.get("token")    
    
    
    # Verify the JWT during the handshake: the voice lookup reads this user's
    # items and zones, so the user id has to come from a valid token.
    user = decode_token_optional(token)
    if not user:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        logger.warning("Audio WebSocket connection rejected: missing or invalid authentication token.")
        return

    await websocket.accept()
    logger.info(f"Client connected to Audio WebSocket stream (Provider: {STT_PROVIDER}).")
    
    try:
        while True:
            audio_bytes = await websocket.receive_bytes()
            if not audio_bytes:
                continue

            if (STT_PROVIDER in ["faster-whisper", "whisper"] and audio_model is None) or \
               (STT_PROVIDER == "openai" and openai_client is None):
                await websocket.send_json({
                    "status": "error",
                    "transcript": "",
                    "response": f"STT provider '{STT_PROVIDER}' is offline or misconfigured."
                })
                continue

            # Save incoming audio stream to a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            try:
                # Transcribe using active provider
                transcript = await transcribe_audio_file(tmp_path)
                logger.info(f"Transcribed audio [{STT_PROVIDER}]: '{transcript}'")

                response_text = f"Genie acknowledges [{STT_PROVIDER}]: \"{transcript or 'Silence detected'}\"."

                if not transcript:
                    continue
                
                # Run Semantic Intent Classification via your QueryClassifier
                classification = query_classifier.classify(transcript)
                intent = classification["intent"]
                payload = classification["payload"]
                logger.info(f"Routed Intent -> [{intent.upper()}] | Payload: {payload}")

                # Push-to-Talk -> Qdrant lookup. Runs for 'locate', and for
                # 'general' too (Ollama often labels a bare "keys" or "my
                # wallet" as general); a 'general' query only uses the lookup
                # if it actually names a registered item or a seen label.
                lookup_result = None
                if intent in ("locate", "general"):
                    target = _lookup_target(intent, payload, transcript)
                    lookup_result = await asyncio.to_thread(_run_voice_lookup, user["id"], target, transcript)
                    if lookup_result and intent != "locate" and not (
                        lookup_result["registered"] or lookup_result["found"]
                    ):
                        lookup_result = None

                # Generate tailored response based on classified intent
                if lookup_result:
                    response_text = lookup_result["message"]
                elif intent == "locate":
                    response_text = f"Genie [Locate Mode]: Scanning spatial memory and vision feeds for target: '{payload}'..."
                elif intent == "note":
                    response_text = f"Genie [Note Logged]: Successfully saved note -> \"{payload}\"."
                elif intent == "alarm":
                    response_text = f"Genie [Alarm/Timer]: Setting up trigger for: '{payload}'."
                else:
                    # General conversation/knowledge fallback using Ollama
                    res = ollama_client.chat(model='llama3', messages=[{'role': 'user', 'content': transcript}])
                    response_text = res['message']['content'].strip()
                
                await websocket.send_json({
                    "status": "success",
                    "intent": intent,
                    "transcript": transcript,
                    "response": response_text,
                    "lookup": lookup_result,
                })

            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    except WebSocketDisconnect:
        logger.info("Client disconnected from Audio WebSocket stream.")
    except Exception as e:
        logger.error(f"Error in audio websocket loop: {e}")
        try:
            await websocket.close()
        except:
            pass
        
class TTSRequest(BaseModel):
    text: str

@router.post("/tts")
async def generate_tts(request: TTSRequest, current_user: dict = Depends(get_current_user)):
    """
    Generates a TTS audio stream from the provided text using gTTS.
    Returns an audio/mpeg streaming response directly to the client browser.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text for TTS generation is required.")

    try:
        tts = gTTS(text=request.text, lang='en', tld='com', slow=False)
        audio_io = io.BytesIO()
        tts.write_to_fp(audio_io)
        audio_io.seek(0)
        
        username = current_user.get('username', 'operator')
        logger.info(f"TTS audio stream successfully generated for user '{username}'.")
        return StreamingResponse(audio_io, media_type="audio/mpeg")
    except Exception as e:
        logger.exception(f"TTS generation failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate TTS audio.")