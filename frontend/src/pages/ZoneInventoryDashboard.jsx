// frontend/src/pages/ZoneInventoryDashboard.jsx
import React, { useState, useEffect, useRef } from 'react';
import { Camera, Sparkles, Flame, Layers, LogOut, Cpu, HardDrive, Video, Mic, MicOff, RefreshCw, Volume2, ImageOff, PlusCircle, ArrowLeft, Search, VolumeX, AlertTriangle, Trash2, ShieldCheck } from 'lucide-react';
import { useAudioWS } from '../hooks/useAudioWS';

// Images come back from Qdrant as base64 thumbnails already wrapped in a
// data URL by the backend (or, later, an S3/GCS URL in `image_url`).
function Thumb({ src, alt, className = '' }) {
  if (!src) {
    return (
      <div className="w-full h-full flex items-center justify-center text-slate-700">
        <ImageOff className="w-6 h-6" />
      </div>
    );
  }
  return <img src={src} alt={alt} className={`w-full h-full object-cover ${className}`} />;
}

const authHeaders = (extra = {}) => ({
  'Authorization': `Bearer ${localStorage.getItem('vision_assist_token')}`,
  ...extra,
});

export default function ZoneInventoryDashboard({ user, onLogout, onToggleCameraFeed, onOpenAdminUsers }) {
  const [zones, setZones] = useState([]);
  const [selectedZone, setSelectedZone] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  
  // Chat History State
  const [chatMessages, setChatMessages] = useState([
    { sender: 'system', message: 'Welcome to Vision Assist Genie! Use Push-to-Talk below to speak your commands.', timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) }
  ]);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const isMutedRef = useRef(false);
  const chatEndRef = useRef(null);
  const audioRef = useRef(null); // Persistent audio reference to prevent garbage collection

  // Real Data State from DB / Vector Store
  const [registeredObjects, setRegisteredObjects] = useState([]);
  const [identifiedObjects, setIdentifiedObjects] = useState([]);
  const [loading, setLoading] = useState(true);
  // null = live zone feed (top 5 from zone_cameras_embeddings);
  // {kind: 'item', id, name} = Qdrant item_embeddings matches for a clicked registered item;
  // {kind: 'voice', name, registered, notice} = Push-to-Talk sightings from zone_cameras_embeddings.
  const [matchMode, setMatchMode] = useState(null);
  const matchModeRef = useRef(null);
  const [registeringId, setRegisteringId] = useState(null);
  const [deletingRegisteredId, setDeletingRegisteredId] = useState(null);

  const [token, setToken] = useState(localStorage.getItem('vision_assist_token'));

  useEffect(() => {
    isMutedRef.current = isMuted;
    if (isMuted && audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
      setIsSpeaking(false);
    }
  }, [isMuted]);

  const toggleMute = () => {
    setIsMuted(prev => !prev);
  };
  
  // Auto-Scroll chat history to the bottom.
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [chatMessages]);

  // Update token state when user logs in successfully
  useEffect(() => {
    const handleStorageChange = () => {
      setToken(localStorage.getItem('vision_assist_token'));
    };
    window.addEventListener('storage', handleStorageChange);
    return () => window.removeEventListener('storage', handleStorageChange);
  }, []);

  // Audio STT WebSocket Hook Connection
  const { isRecording, voiceResult, startRecording, stopRecording, wsConnected } = useAudioWS(token);

  // Helper to add messages & play backend TTS response
  const handleAssistantResponse = async (message) => {
    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setChatMessages(prev => [...prev, { sender: 'assistant', message, timestamp: timeStr }]);
    if (!isMutedRef.current) {
      await speakText(message);
    }
  };

  // Standalone text-to-speech speaker for automated responses or manual replay
  const speakText = async (textToSpeak) => {
    try {
      setIsSpeaking(true);
      const res = await fetch('/tts', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${localStorage.getItem('vision_assist_token')}`
        },
        body: JSON.stringify({ text: textToSpeak })
      });
      
      if (res.ok) {
        const audioBlob = await res.blob();
        const playableBlob = new Blob([audioBlob], { type: 'audio/mpeg' });
        const audioUrl = URL.createObjectURL(playableBlob);
        
        if (audioRef.current) {
          audioRef.current.pause();
        }
        
        const audio = new Audio(audioUrl);
        audioRef.current = audio;
        
        audio.onended = () => {
          setIsSpeaking(false);
          URL.revokeObjectURL(audioUrl);
        };
        audio.onerror = (e) => {
          console.error("Audio playback error:", e);
          setIsSpeaking(false);
        };
        
        const playPromise = audio.play();
        if (playPromise !== undefined) {
          playPromise.catch(error => {
            console.error("Browser blocked audio playback:", error);
            setIsSpeaking(false);
          });
        }
      } else {
        console.error("Failed to fetch TTS audio:", res.statusText);
        setIsSpeaking(false);
      }
    } catch (err) {
      console.error("Failed to request TTS:", err);
      setIsSpeaking(false);
    }
  };

  // 1. Fetch Zones from PostgreSQL DB on mount
  const fetchZones = async () => {
    try {
      const res = await fetch('/api/v1/zones', {
        headers: { 'Authorization': `Bearer ${localStorage.getItem('vision_assist_token')}` }
      });
      if (res.ok) {
        const data = await res.json();
        if (data.zones && data.zones.length > 0) {
          setZones(data.zones);
          setSelectedZone(data.zones[0].id); // Default to first DB zone
        }
      }
    } catch (err) {
      console.error("Failed to load zones from database:", err);
      const fallbackZones = [
        { id: 1, name: 'Zone 1: Main Living Zone' },
        { id: 2, name: 'Zone 2: Master Bedroom' },
        { id: 3, name: 'Zone 3: Kitchen Zone' }
      ];
      setZones(fallbackZones);
      setSelectedZone(fallbackZones[0].id);
    }
  };

  // 2. Fetch Registered Items from Backend DB / Qdrant
  const fetchRegisteredObjects = async () => {
    try {
      const res = await fetch('/api/v1/items/registered', { headers: authHeaders() });
      if (res.ok) {
        const data = await res.json();
        setRegisteredObjects(data.items || []);
      }
    } catch (err) {
      console.error("Failed to load registered objects:", err);
    }
  };

  // 3. Top 5 objects seen on this zone's live feed (Qdrant zone_cameras_embeddings, RRF-ranked)
  const fetchZoneIdentifiedObjects = async (zoneId) => {
    try {
      const res = await fetch(`/api/v1/zones/${zoneId}/detected?limit=5`, { headers: authHeaders() });
      // Don't clobber a registered-item match view that was opened mid-request.
      if (res.ok && !matchModeRef.current) {
        const data = await res.json();
        setIdentifiedObjects(data.detected_items || []);
      }
    } catch (err) {
      console.error("Failed to load active zone objects:", err);
    }
  };

  // Initial Load: Fetch Zones on Mount
  useEffect(() => {
    fetchZones();
  }, []);

  // Fetch zone items & setup polling whenever selectedZone changes
  useEffect(() => {
    if (!selectedZone) return;
    matchModeRef.current = null;
    setMatchMode(null);
    setLoading(true);
    Promise.all([
      fetchRegisteredObjects(),
      fetchZoneIdentifiedObjects(selectedZone)
    ]).finally(() => setLoading(false));

    const interval = setInterval(() => {
      if (!matchModeRef.current) fetchZoneIdentifiedObjects(selectedZone);
    }, 9500);

    return () => clearInterval(interval);
  }, [selectedZone]);

  // Push-to-Talk reply: log the transcript, show any Qdrant sightings under
  // Objects Identified, then speak the Genie response.
  useEffect(() => {
    if (!voiceResult) return;
    const { transcript, response, lookup } = voiceResult;
    if (transcript) {
      setSearchQuery(transcript);
      const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      setChatMessages(prev => [...prev, { sender: 'user', message: transcript, timestamp: timeStr }]);
    }
    if (lookup) {
      const mode = {
        kind: 'voice',
        id: lookup.item?.id,              // highlights the registered item, if any
        name: lookup.item?.name || lookup.query,
        registered: !!lookup.registered,
        notice: lookup.notice,
      };
      matchModeRef.current = mode;
      setMatchMode(mode);
      setIdentifiedObjects(lookup.results || []);
    }
    if (response) {
      handleAssistantResponse(response);
    }
  }, [voiceResult?.seq]);

  // 4. Registered item clicked -> its embedding (Postgres items.embedding) is
  //    searched against Qdrant item_embeddings; matches replace the
  //    Objects Identified panel until "Back to live feed".
  const handleSearchRegisteredItem = async (item) => {
    if (deletingRegisteredId === item.id) return;
    setSearchQuery(item.name);
    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setChatMessages(prev => [...prev, { sender: 'user', message: `Query: ${item.name}`, timestamp: timeStr }]);

    try {
      const res = await fetch(`/api/v1/items/${encodeURIComponent(item.id)}/matches?limit=5`, { headers: authHeaders() });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        handleAssistantResponse(data.detail || `Unable to look up ${item.name} in the vector index.`);
        return;
      }
      const mode = { kind: 'item', id: item.id, name: item.name };
      matchModeRef.current = mode;
      setMatchMode(mode);
      setIdentifiedObjects(data.matches || []);
      const others = (data.matches || []).filter(m => !m.is_self);
      handleAssistantResponse(
        others.length
          ? `${item.name}: ${others.length} similar registered item${others.length > 1 ? 's' : ''}, closest is "${others[0].name}" (${(others[0].confidence * 100).toFixed(0)}% similarity).`
          : `${item.name} is in the vector index; no other similar registered items yet.`
      );
    } catch {
      handleAssistantResponse(`Unable to locate ${item.name} in active vector indices.`);
    }
  };

  const handleBackToLiveFeed = () => {
    matchModeRef.current = null;
    setMatchMode(null);
    setIdentifiedObjects([]);
    if (selectedZone) fetchZoneIdentifiedObjects(selectedZone);
  };

  // Remove a registered item from Postgres and Qdrant item_embeddings.
  const handleDeleteRegisteredItem = async (item, e) => {
    e.stopPropagation();
    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setChatMessages(prev => [...prev, { sender: 'user', message: `Remove registered object: ${item.name}`, timestamp: timeStr }]);
    setDeletingRegisteredId(item.id);

    try {
      const res = await fetch(`/api/v1/items/${encodeURIComponent(item.id)}`, {
        method: 'DELETE',
        headers: authHeaders(),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setRegisteredObjects(prev => prev.filter(obj => obj.id !== item.id));
        if (matchModeRef.current?.kind === 'item' && matchModeRef.current?.id === item.id) {
          handleBackToLiveFeed();
        }
        handleAssistantResponse(`Removed "${item.name}" from registered objects.`);
      } else {
        handleAssistantResponse(`Failed to remove ${item.name}: ${data.detail || res.statusText}`);
      }
    } catch {
      handleAssistantResponse(`Failed to remove ${item.name}. Check backend log stream.`);
    } finally {
      setDeletingRegisteredId(null);
    }
  };

  // 5. Register button -> copy the sighting (image + metadata + vector) from
  //    zone_cameras_embeddings into item_embeddings; backend stores the
  //    returned embedding in Postgres items.embedding.
  const handleRegisterIdentifiedItem = async (item) => {
    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setChatMessages(prev => [...prev, { sender: 'user', message: `Register object: ${item.name}`, timestamp: timeStr }]);
    setRegisteringId(item.id);

    const body = item.detection_id
      ? { detection_id: item.detection_id }
      : { name: item.name, image: item.image, zone_id: selectedZone, confidence: item.confidence };

    try {
      const res = await fetch('/api/v1/items/register', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        handleAssistantResponse(`Registered "${data.item_name || item.name}" to the item vector index.`);
        fetchRegisteredObjects(); // Refresh left panel list
      } else {
        handleAssistantResponse(`Failed to register ${item.name}: ${data.detail || res.statusText}`);
      }
    } catch {
      handleAssistantResponse(`Failed to register ${item.name}. Check backend log stream.`);
    } finally {
      setRegisteringId(null);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      
      {/* Top Navigation Header */}
      <header className="border-b border-slate-800 px-6 py-3.5 flex justify-between items-center bg-slate-900/60 backdrop-blur-md">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-amber-500/10 border border-amber-500/30 rounded-xl">
            <Camera className="text-amber-400 w-5 h-5" />
          </div>
          <h1 className="font-bold text-lg tracking-tight flex items-center gap-2">
            Vision Assist <span className="text-[10px] bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 px-2 py-0.5 rounded-full font-mono">v2.0 Pro</span>
          </h1>
        </div>

        <div className="flex items-center gap-6 text-xs">
          <div className="hidden md:flex items-center gap-4 text-slate-400">
            <span className="flex items-center gap-1.5"><Cpu className="w-3.5 h-3.5 text-cyan-400" /> Fine-tuned YOLO</span>
            <span className="flex items-center gap-1.5"><HardDrive className="w-3.5 h-3.5 text-indigo-400" /> Ollama</span>
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-pulse" />
          </div>

          <div className="flex items-center gap-3 border-l border-slate-800 pl-6">
            {user?.role === 2 && onOpenAdminUsers && (
              <button
                type="button"
                onClick={onOpenAdminUsers}
                className="px-3 py-1.5 bg-amber-500/10 hover:bg-amber-500/20 text-amber-300 rounded-lg transition-colors border border-amber-500/30 flex items-center gap-1.5 font-medium cursor-pointer"
              >
                <ShieldCheck className="w-3.5 h-3.5" /> Add User
              </button>
            )}

            <button
              onClick={onToggleCameraFeed}
              className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-cyan-300 rounded-lg transition-colors border border-slate-700 flex items-center gap-1.5 font-medium cursor-pointer"
            >
              <Video className="w-3.5 h-3.5" /> Camera Stream
            </button>

            <span className="text-amber-300 font-medium">@{user?.username || 'operator'}</span>
            
            <button
              onClick={onLogout}
              className="p-2 bg-slate-800 hover:bg-rose-950/80 text-slate-400 hover:text-rose-400 transition-colors rounded-lg border border-slate-700 cursor-pointer"
              title="Logout"
            >
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      {/* Main Split Layout */}
      <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-6 p-6">
        
        {/* Left Panel: Registered DB Objects */}
        <section className="lg:col-span-7 bg-slate-900/80 border border-slate-800 rounded-2xl p-6 flex flex-col justify-between shadow-xl">
          <div>
            <div className="flex justify-between items-center border-b border-slate-800 pb-3 mb-6">
              <h2 className="font-semibold text-sm text-slate-200 tracking-wide uppercase flex items-center gap-2">
                Registered Objects
                {loading && <RefreshCw className="w-3.5 h-3.5 text-cyan-400 animate-spin" />}
              </h2>
              <span className="text-xs text-slate-400 font-mono">PostgreSQL / Qdrant Active</span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 max-h-[420px] overflow-y-auto pr-1">
              {registeredObjects.length > 0 ? (
                registeredObjects.map((item) => (
                  <div 
                    key={item.id}
                    onClick={() => handleSearchRegisteredItem(item)}
                    className={`group bg-slate-950/70 border ${matchMode?.id === item.id ? 'border-cyan-500' : 'border-slate-800'} hover:border-cyan-500/50 rounded-xl p-3 flex flex-col items-center justify-between cursor-pointer transition-all hover:shadow-lg hover:shadow-cyan-950/40`}
                  >
                    <div className="w-full aspect-square bg-slate-900 rounded-lg overflow-hidden mb-3 border border-slate-800">
                      <Thumb src={item.image_url || item.image} alt={item.name} className="group-hover:scale-105 transition-transform" />
                    </div>
                    <div className="text-center">
                      <span className="block font-medium text-slate-100 text-sm">{item.name}</span>
                      <span className="text-[11px] text-amber-400/90 underline group-hover:text-amber-300">
                        (Click to find matches)
                      </span>
                      <button
                        type="button"
                        onClick={(e) => handleDeleteRegisteredItem(item, e)}
                        disabled={deletingRegisteredId === item.id}
                        className="mt-2 w-full flex items-center justify-center gap-1 text-[10px] font-semibold text-rose-300 bg-rose-950/30 hover:bg-rose-900/50 border border-rose-800/60 rounded px-1.5 py-1 cursor-pointer disabled:opacity-50 disabled:cursor-wait transition-colors"
                      >
                        {deletingRegisteredId === item.id
                          ? <RefreshCw className="w-3 h-3 animate-spin" />
                          : <Trash2 className="w-3 h-3" />}
                        Remove
                      </button>                      
                    </div>
                  </div>
                ))
              ) : (
                <div className="col-span-3 text-center py-8 text-xs text-slate-500">
                  No registered items stored in database vector index yet.
                </div>
              )}
            </div>
          </div>

          {/* Audio Push-To-Talk Control Bar */}
          <div className="mt-8 bg-slate-950 border border-slate-800 rounded-xl p-4 flex items-center justify-between">
            <button 
              onClick={isRecording ? stopRecording : startRecording}
              className={`flex items-center gap-2 font-semibold px-5 py-2.5 rounded-lg text-sm transition shadow-lg cursor-pointer ${
                isRecording 
                  ? 'bg-rose-600 hover:bg-rose-500 text-white animate-pulse shadow-rose-900/30' 
                  : 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-emerald-900/30'
              }`}
            >
              {isRecording ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
              <span>{isRecording ? 'Listening... (Release)' : 'Push to Talk'}</span>
            </button>
            
            <div className="flex items-center gap-2 text-xs text-slate-400 font-mono">
              <span className={`w-2 h-2 rounded-full ${wsConnected ? 'bg-emerald-500 animate-pulse' : 'bg-slate-600'}`} />
              WS Audio: {wsConnected ? 'Connected' : 'Disconnected'}
            </div>
          </div>
        </section>

        {/* Right Panel: Objects Identified in Active Zone & Voice History Log */}
        <section className="lg:col-span-5 bg-slate-900/80 border border-slate-800 rounded-2xl p-6 flex flex-col justify-between shadow-xl space-y-6">
          <div>
            <div className="flex justify-between items-center border-b border-slate-800 pb-3 mb-4">
              <h2 className="font-semibold text-sm text-slate-200 tracking-wide uppercase flex items-center gap-2">
                {matchMode ? (
                  <>
                    {matchMode.kind === 'voice'
                      ? <Mic className="w-3.5 h-3.5 text-amber-400" />
                      : <Search className="w-3.5 h-3.5 text-cyan-400" />}
                    <span className="normal-case truncate max-w-[9rem]" title={matchMode.name}>
                      {matchMode.kind === 'voice' ? 'Voice' : 'Matches'}: {matchMode.name}
                    </span>
                    {matchMode.kind === 'voice' && (
                      <span className={`text-[9px] normal-case font-medium px-1.5 py-0.5 rounded border ${
                        matchMode.registered
                          ? 'text-cyan-300 border-cyan-800 bg-cyan-950/40'
                          : 'text-amber-300 border-amber-800 bg-amber-950/40'
                      }`}>
                        {matchMode.registered ? 'registered' : 'not registered'}
                      </span>
                    )}
                    <button
                      onClick={handleBackToLiveFeed}
                      className="ml-1 flex items-center gap-1 text-[10px] font-medium normal-case text-cyan-300 bg-slate-800 hover:bg-slate-700 border border-slate-700 px-2 py-0.5 rounded cursor-pointer"
                    >
                      <ArrowLeft className="w-3 h-3" /> Live feed
                    </button>
                  </>
                ) : (
                  <><span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" /> Objects Identified <span className="text-[10px] text-slate-500 normal-case font-normal">top 5</span></>
                )}
              </h2>
              
              {/* Dynamic Zone Selector */}
              <div className="flex items-center gap-1.5 bg-slate-950 border border-slate-700/80 px-3 py-1 rounded-lg text-xs">
                <Layers className="w-3.5 h-3.5 text-cyan-400" />
                <select 
                  value={selectedZone} 
                  onChange={(e) => setSelectedZone(Number(e.target.value))}
                  className="bg-transparent text-slate-200 focus:outline-none cursor-pointer"
                >
                  {zones && zones.length > 0 ? (
                    zones.map((zone) => (
                      <option key={zone.id} value={zone.id} className="bg-slate-900 text-slate-100">
                        {zone.name}
                      </option>
                    ))
                  ) : (
                    <option value="" disabled className="bg-slate-900 text-slate-400">
                      Loading zones...
                    </option>
                  )}
                </select>
              </div>
            </div>

            {matchMode?.kind === 'voice' && !matchMode.registered && (
              <div className="mb-3 flex items-start gap-2 text-[11px] leading-snug text-amber-200 bg-amber-950/30 border border-amber-800/50 rounded-lg px-2.5 py-2">
                <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0 text-amber-400" />
                <span>{matchMode.notice || `"${matchMode.name}" is not a registered item. Register it for better results.`}</span>
              </div>
            )}

            <div className="grid grid-cols-3 gap-3">
              {identifiedObjects.length > 0 ? (
                identifiedObjects.map((obj) => (
                  <div
                    key={obj.id}
                    title={obj.description || obj.name}
                    className={`group bg-slate-950/80 border ${obj.is_self ? 'border-cyan-600/60' : 'border-slate-800'} hover:border-emerald-500/50 rounded-xl p-2 flex flex-col items-center justify-between transition-all`}
                  >
                    <div className="w-full aspect-square bg-slate-900 rounded-lg overflow-hidden mb-2 border border-slate-800">
                      <Thumb src={obj.image_url || obj.image} alt={obj.name} className="group-hover:scale-105 transition-transform" />
                    </div>
                    <div className="text-center w-full">
                      <span className="block font-medium text-slate-200 text-xs truncate">{obj.name}</span>
                      {typeof obj.confidence === 'number' && (
                        <span className="block text-[10px] text-slate-400 font-mono">
                          {matchMode?.kind === 'item' ? 'sim' : 'conf'} {(obj.confidence * 100).toFixed(0)}%
                          {!matchMode && obj.sightings > 1 ? ` · ${obj.sightings}x` : ''}
                          {obj.is_self ? ' · this item' : ''}
                        </span>
                      )}
                      {matchMode?.kind === 'voice' && (
                        <span className="block text-[10px] text-slate-500 truncate" title={`${obj.zone_name || ''} · ${obj.camera_id || ''}`}>
                          {obj.zone_name || `zone ${obj.zone_id}`} · {obj.seen_ago}
                        </span>
                      )}
                      {/* Live feed, or a voice query for an unregistered item: offer registration. */}
                      {(!matchMode || (matchMode.kind === 'voice' && !matchMode.registered && obj.detection_id)) && (
                        <button
                          onClick={() => handleRegisterIdentifiedItem(obj)}
                          disabled={registeringId === obj.id}
                          className="mt-1.5 w-full flex items-center justify-center gap-1 text-[10px] font-semibold text-emerald-300 bg-emerald-950/40 hover:bg-emerald-900/50 border border-emerald-800/60 rounded px-1.5 py-1 cursor-pointer disabled:opacity-50 disabled:cursor-wait"
                        >
                          {registeringId === obj.id
                            ? <RefreshCw className="w-3 h-3 animate-spin" />
                            : <PlusCircle className="w-3 h-3" />}
                          Register image
                        </button>
                      )}
                    </div>
                  </div>
                ))
              ) : (
                <div className="col-span-3 text-center py-6 text-xs text-slate-500">
                  {!matchMode
                    ? 'No objects yet - open Camera Stream for this zone to start capturing.'
                    : matchMode.kind === 'voice'
                      ? `No camera sightings of "${matchMode.name}" in your zones yet.`
                      : 'No matches in the item vector index.'}
                </div>
              )}
            </div>
          </div>

          {/* Genie Voice History Panel */}
          <div className="border-t border-slate-800 pt-4 space-y-3 flex flex-col flex-1">
            <div className="flex items-center justify-between">
              <h3 className="font-semibold text-xs text-amber-300 flex items-center gap-1.5 uppercase tracking-wider">
                <Sparkles className="w-3.5 h-3.5 text-amber-400" /> Genie Voice History
              </h3>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={toggleMute}
                  title={isMuted ? 'Unmute TTS voice output' : 'Mute TTS voice output'}
                  className={`flex items-center gap-1 text-[10px] font-mono px-2 py-0.5 rounded border cursor-pointer transition-colors ${
                    isMuted
                      ? 'text-rose-300 bg-rose-950/50 border-rose-800/70 hover:bg-rose-900/50'
                      : 'text-slate-300 bg-slate-950 border-slate-800 hover:border-slate-700'
                  }`}
                >
                  {isMuted ? <VolumeX className="w-3 h-3 text-rose-400" /> : <Volume2 className="w-3 h-3 text-cyan-400" />}
                  {isMuted ? 'Muted' : 'Mute'}
                </button>
                <div className="flex items-center gap-1 text-[10px] font-mono text-cyan-400 bg-slate-950 px-2 py-0.5 rounded border border-slate-800">
                  <Volume2 className={`w-3 h-3 ${isSpeaking ? 'animate-bounce text-emerald-400' : 'text-slate-500'}`} />
                  {isSpeaking ? 'Speaking...' : 'tts:Ready'}
                </div>
              </div>
            </div>

            {/* Scrollable History Log Box */}
            <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl text-xs space-y-2.5 overflow-y-auto max-h-[190px] pr-1 flex-1">
              {chatMessages.map((msg, idx) => (
                <div 
                  key={idx} 
                  className={`p-2 rounded-lg flex flex-col ${
                    msg.sender === 'user' 
                      ? 'bg-slate-900/90 text-amber-200 border border-slate-800 ml-4' 
                      : msg.sender === 'assistant'
                      ? 'bg-indigo-950/40 text-slate-200 border border-indigo-900/30 mr-4'
                      : 'bg-slate-900/40 text-slate-400 border border-slate-800 text-center italic'
                  }`}
                >
                  {msg.sender !== 'system' && (
                    <div className="flex justify-between items-center text-[9px] text-slate-400 font-mono mb-1">
                      <span className="uppercase font-semibold">{msg.sender === 'user' ? 'Operator' : 'Genie'}</span>
                      <span>{msg.timestamp}</span>
                    </div>
                  )}
                  <p className="leading-relaxed">{msg.message}</p>
                  {/* Replay Audio Button for Assistant Messages */}
                  {msg.sender === 'assistant' && (
                    <button 
                      onClick={() => speakText(msg.message)}
                      className="mt-2 self-start flex items-center gap-1 text-[10px] text-cyan-400 hover:text-cyan-300 cursor-pointer transition-colors"
                    >
                      <Volume2 className="w-3 h-3" /> Replay Audio
                    </button>
                  )}                  
                </div>
              ))}
              <div ref={chatEndRef} />
            </div>

            <div className="bg-gradient-to-br from-indigo-950/50 to-slate-950 border border-amber-500/30 p-2.5 rounded-xl text-xs shadow-inner flex items-center justify-between">
              <span className="text-[11px] text-slate-300 italic">
                {searchQuery ? `Last Voice Query: "${searchQuery}"` : "Hold 'Push to Talk' and speak your command..."}
              </span>
              <Flame className="w-3.5 h-3.5 text-amber-400 shrink-0" />
            </div>
          </div>
        </section>

      </main>
    </div>
  );
}