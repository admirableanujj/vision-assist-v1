import React, { useState, useEffect } from 'react';
import LoginModal from './components/LoginModal';
import ZoneInventoryDashboard from './pages/ZoneInventoryDashboard';
import CameraFeedDashboard from './pages/CameraFeedDashboard';
import AdminUsersDashboard from './pages/AdminUsersDashboard';
import { Flame, Sparkles, RotateCcw } from 'lucide-react';

class DashboardErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    console.error('Dashboard render error:', error, info);
  }

  handleReset = () => {
    this.setState({ error: null });
    if (this.props.onReset) {
      this.props.onReset();
    }
  };

  render() {
    if (this.state.error) {
      return (
        <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col items-center justify-center p-6 font-sans">
          <div className="max-w-lg w-full bg-slate-900 border border-rose-800/60 rounded-2xl p-6 space-y-4 shadow-xl">
            <h2 className="text-base font-semibold text-rose-400">Dashboard Render Error</h2>
            <p className="text-xs text-slate-300 leading-relaxed">
              A component error interrupted rendering. You can reload the view or return to the inventory screen.
            </p>
            <pre className="bg-slate-950 border border-slate-800 rounded-xl p-3 text-[11px] text-rose-200 font-mono overflow-x-auto whitespace-pre-wrap">
              {this.state.error?.message || String(this.state.error)}
            </pre>
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={this.handleReset}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold cursor-pointer transition-colors"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Retry View
              </button>
              {this.props.onLogout && (
                <button
                  type="button"
                  onClick={this.props.onLogout}
                  className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700 cursor-pointer transition-colors"
                >
                  Logout
                </button>
              )}
            </div>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

export default function App() {
  const [user, setUser] = useState(null);
  const [isLoginOpen, setIsLoginOpen] = useState(false);
  const [activeView, setActiveView] = useState('inventory'); // 'inventory' | 'camera' | 'admin'

  // Check for stored token and user session on mount
  useEffect(() => {
    const token = localStorage.getItem('vision_assist_token');
    const savedUser = localStorage.getItem('vision_assist_user');

    if (token && savedUser) {
      try {
        setUser(JSON.parse(savedUser));
      } catch {
        handleLogout();
      }
    } else {
      setIsLoginOpen(true);
    }
  }, []);

  const handleLoginSuccess = (userData) => {
    setUser(userData);
    localStorage.setItem('vision_assist_user', JSON.stringify(userData));
    setIsLoginOpen(false);
    setActiveView('inventory');
  };

  const handleLogout = () => {
    localStorage.removeItem('vision_assist_token');
    localStorage.removeItem('vision_assist_user');
    setUser(null);
    setIsLoginOpen(true);
  };

  const isAdmin = user?.role === 2;
  const effectiveView = activeView === 'admin' && !isAdmin ? 'inventory' : activeView;

  // If unauthenticated, present the landing state with the LoginModal open
  if (!user) {
    return (
      <div className="min-h-screen bg-slate-950 flex flex-col items-center justify-center p-6 text-center font-sans">
        <div className="inline-flex items-center justify-center w-20 h-20 rounded-full bg-gradient-to-tr from-amber-500/20 to-cyan-500/20 border border-amber-400/40 mb-6 shadow-2xl shadow-amber-500/20">
          <Flame className="w-10 h-10 text-amber-400 animate-pulse" />
        </div>
        <h1 className="text-4xl font-bold bg-gradient-to-r from-amber-200 via-amber-400 to-cyan-300 bg-clip-text text-transparent mb-3">
          Vision Assist v2.0 Pro
        </h1>
        <p className="text-slate-400 max-w-md mb-8 text-sm leading-relaxed">
          Spatial intelligence, voice reasoning, and real-time vision streams. Authenticate with the Genie to enter.
        </p>
        <button
          onClick={() => setIsLoginOpen(true)}
          className="inline-flex items-center gap-2 bg-gradient-to-r from-amber-500 to-cyan-500 text-slate-950 font-semibold px-6 py-3 rounded-xl hover:opacity-90 transition-all shadow-lg shadow-amber-500/20 cursor-pointer"
        >
          <Sparkles className="w-5 h-5" /> Summon Genie Portal
        </button>

        <LoginModal
          isOpen={isLoginOpen}
          onClose={() => {
            // Only allow closing if a user session is active
            if (user) setIsLoginOpen(false);
          }}
          onLoginSuccess={handleLoginSuccess}
        />
      </div>
    );
  }

  return (
    <DashboardErrorBoundary
      onLogout={handleLogout}
      onReset={() => setActiveView('inventory')}
    >
      {effectiveView === 'admin' && isAdmin ? (
        <AdminUsersDashboard
          user={user}
          onLogout={handleLogout}
          onBackToDashboard={() => setActiveView('inventory')}
        />
      ) : effectiveView === 'camera' ? (
        <CameraFeedDashboard
          user={user}
          onLogout={handleLogout}
          onToggleDashboard={() => setActiveView('inventory')}
        />
      ) : (
        <ZoneInventoryDashboard
          user={user}
          onLogout={handleLogout}
          onToggleCameraFeed={() => setActiveView('camera')}
          onOpenAdminUsers={isAdmin ? () => setActiveView('admin') : undefined}
        />
      )}
    </DashboardErrorBoundary>
  );
}