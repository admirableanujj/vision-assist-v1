import React, { useState } from 'react';
import { UserPlus, ArrowLeft, LogOut, ShieldCheck, CheckCircle2, AlertCircle } from 'lucide-react';

export default function AdminUsersDashboard({ user, onLogout, onBackToDashboard }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [role, setRole] = useState(1);
  const [submitting, setSubmitting] = useState(false);
  const [feedback, setFeedback] = useState(null); // { type: 'success' | 'error', text: string }

  if (user?.role !== 2) {
    return (
      <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col items-center justify-center p-6">
        <div className="bg-slate-900 border border-rose-800/60 rounded-2xl p-6 max-w-md text-center space-y-4">
          <p className="text-rose-400 font-semibold">Access Denied</p>
          <p className="text-xs text-slate-300">This screen is restricted to admin users (role=2).</p>
          <button
            type="button"
            onClick={onBackToDashboard}
            className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium cursor-pointer"
          >
            Back to Dashboard
          </button>
        </div>
      </div>
    );
  }

  const handleSubmit = async (e) => {
    e.preventDefault();
    setFeedback(null);
    setSubmitting(true);

    try {
      const token = localStorage.getItem('vision_assist_token');
      const res = await fetch('/api/v1/auth/users', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`,
        },
        body: JSON.stringify({
          username: username.trim(),
          password,
          role: Number(role),
        }),
      });

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setFeedback({
          type: 'error',
          text: data.detail || `Failed to create user (${res.status}).`,
        });
        return;
      }

      setFeedback({
        type: 'success',
        text: `Created user "${data.user?.username || username.trim()}" with role ${Number(role) === 2 ? 'Admin (2)' : 'Operator (1)'}.`,
      });
      setUsername('');
      setPassword('');
      setRole(1);
    } catch {
      setFeedback({
        type: 'error',
        text: 'Network error while creating user.',
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <header className="border-b border-slate-800 px-6 py-3.5 flex justify-between items-center bg-slate-900/60 backdrop-blur-md">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-amber-500/10 border border-amber-500/30 rounded-xl">
            <ShieldCheck className="text-amber-400 w-5 h-5" />
          </div>
          <h1 className="font-bold text-lg tracking-tight flex items-center gap-2">
            Admin User Management
            <span className="text-[10px] bg-amber-500/10 text-amber-300 border border-amber-500/30 px-2 py-0.5 rounded-full font-mono">
              ROLE 2
            </span>
          </h1>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <button
            type="button"
            onClick={onBackToDashboard}
            className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-cyan-300 rounded-lg transition-colors border border-slate-700 flex items-center gap-1.5 font-medium cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Inventory Dashboard
          </button>

          <span className="text-amber-300 font-medium">@{user?.username || 'admin'}</span>

          <button
            type="button"
            onClick={onLogout}
            className="p-2 bg-slate-800 hover:bg-rose-950/80 text-slate-400 hover:text-rose-400 transition-colors rounded-lg border border-slate-700 cursor-pointer"
            title="Logout"
          >
            <LogOut className="w-4 h-4" />
          </button>
        </div>
      </header>

      <main className="flex-1 flex items-center justify-center p-6">
        <section className="w-full max-w-md bg-slate-900/80 border border-slate-800 rounded-2xl p-6 shadow-xl space-y-5">
          <div className="border-b border-slate-800 pb-3">
            <h2 className="font-semibold text-sm text-slate-200 tracking-wide uppercase flex items-center gap-2">
              <UserPlus className="w-4 h-4 text-emerald-400" /> Add New User
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Create credentials and assign a role for Vision Assist access.
            </p>
          </div>

          {feedback && (
            <div
              className={`flex items-start gap-2 text-xs rounded-xl p-3 border ${
                feedback.type === 'success'
                  ? 'bg-emerald-950/40 border-emerald-800/60 text-emerald-200'
                  : 'bg-rose-950/40 border-rose-800/60 text-rose-200'
              }`}
            >
              {feedback.type === 'success' ? (
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
              ) : (
                <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
              )}
              <span>{feedback.text}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4 text-xs">
            <div>
              <label className="block text-slate-300 font-medium mb-1.5">Username</label>
              <input
                type="text"
                required
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="e.g. operator_2"
                className="w-full bg-slate-950 border border-slate-700 focus:border-cyan-500 rounded-xl px-3.5 py-2.5 text-slate-100 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-slate-300 font-medium mb-1.5">Password</label>
              <input
                type="password"
                required
                minLength={6}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Minimum 6 characters"
                className="w-full bg-slate-950 border border-slate-700 focus:border-cyan-500 rounded-xl px-3.5 py-2.5 text-slate-100 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-slate-300 font-medium mb-1.5">Role</label>
              <select
                value={role}
                onChange={(e) => setRole(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-700 focus:border-cyan-500 rounded-xl px-3.5 py-2.5 text-slate-100 focus:outline-none cursor-pointer"
              >
                <option value={1}>Operator (role=1)</option>
                <option value={2}>Admin (role=2)</option>
              </select>
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="w-full py-2.5 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 disabled:cursor-wait text-white font-semibold flex items-center justify-center gap-2 transition-colors cursor-pointer"
            >
              <UserPlus className="w-4 h-4" />
              <span>{submitting ? 'Creating User...' : 'Create User'}</span>
            </button>
          </form>
        </section>
      </main>
    </div>
  );
}