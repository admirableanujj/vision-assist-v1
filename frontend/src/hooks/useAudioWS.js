import { useState, useRef, useCallback, useEffect } from 'react';

export function useAudioWS(authToken) {
  const [isRecording, setIsRecording] = useState(false);
  const [transcript, setTranscript] = useState('');
  const [aiResponse, setAiResponse] = useState('');
  const [wsConnected, setWsConnected] = useState(false);
  // One object per server reply, with an increasing `seq`, so consumers can
  // react to every reply — even when the same words are spoken twice (the
  // transcript/aiResponse strings alone wouldn't change in that case).
  // `lookup` is the Push-to-Talk -> Qdrant result (null when not applicable).
  const [voiceResult, setVoiceResult] = useState(null);

  const wsRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);

  // Re-run connection whenever authToken changes or becomes available
  useEffect(() => {
    const token = authToken || localStorage.getItem('vision_assist_token');
  
    // STRICT GUARD: Do not attempt connection if token is missing or invalid
    if (!token || token === 'null' || token === 'undefined' || token.trim() === '') {
      console.log("Audio WS: Skipping connection attempt (Waiting for valid auth token).");
      return;
    } 
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws/audio?token=${encodeURIComponent(token)}`;

    
    console.log("Connecting Audio WebSocket to:", wsUrl);
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      console.log("Audio WebSocket connected successfully!");
      setWsConnected(true);
    };

    ws.onclose = (event) => {
      console.log("Audio WebSocket closed", event.code, event.reason);
      setWsConnected(false);
    };

    ws.onerror = (err) => {
      console.error("Audio WebSocket error:", err);
      setWsConnected(false);
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.transcript) setTranscript(data.transcript);
        if (data.response) setAiResponse(data.response);
        if (data.message && !data.response) setAiResponse(data.message);
        setVoiceResult(prev => ({
          seq: (prev?.seq || 0) + 1,
          status: data.status,
          intent: data.intent || null,
          transcript: data.transcript || '',
          response: data.response || data.message || '',
          lookup: data.lookup || null,
        }));
      } catch (err) {
        console.error("Failed to parse audio response JSON:", err);
      }
    };

    return () => {
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
    };
  }, [authToken]); //Triggers reconnection as soon as token is set after login

  // Start Recording Audio (Push-to-Talk Press)
  const startRecording = async () => {
    setTranscript('');
    setAiResponse('');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
      mediaRecorderRef.current = mediaRecorder;
      audioChunksRef.current = [];

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        
        // Send recorded audio blob over WebSocket to FastAPI backend
        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(audioBlob);
        } else {
          console.warn("Audio WebSocket is not open. Trying to reconnect...");
          // Fallback or retry logic if needed
        }

        // Stop all microphone tracks to release hardware
        stream.getTracks().forEach(track => track.stop());
      };

      mediaRecorder.start();
      setIsRecording(true);
    } catch (err) {
      console.error("Microphone access or recording error:", err);
      setIsRecording(false);
      setAiResponse("Microphone permission denied or hardware unavailable.");
    }
  };

  // Stop Recording Audio (Push-to-Talk Release)
  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  };

  return {
    isRecording,
    transcript,
    aiResponse,
    voiceResult,
    wsConnected,
    startRecording,
    stopRecording,
    // Aliases for compatibility if needed elsewhere
    isListening: isRecording,
    genieResponse: aiResponse,
    audioWsConnected: wsConnected,
    startListening: startRecording,
    stopListening: stopRecording,
  };
}