import React from 'react';
import { BrowserRouter as Router, Routes, Route, NavLink } from 'react-router-dom';
import { ShieldAlert, History, BarChart3, ScanFace, FileBarChart } from 'lucide-react';
import UploadPage from './pages/UploadPage';
import ResultPage from './pages/ResultPage';
import HistoryPage from './pages/HistoryPage';
import EvaluatePage from './pages/EvaluatePage';
import ReportPage from './pages/ReportPage';

const Navbar = () => {
  return (
    <nav
      className="fixed top-0 inset-x-0 z-50 bg-slate-950/60 backdrop-blur-xl border-b border-slate-800/50"
      style={{ height: '5rem' }}
    >
      <div
        className="h-full max-w-7xl mx-auto flex items-center justify-between"
        style={{ paddingLeft: '2rem', paddingRight: '2rem' }}
      >
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 bg-gradient-to-tr from-indigo-500 to-cyan-400 rounded-xl flex items-center justify-center shadow-lg shadow-indigo-500/10">
            <ShieldAlert size={20} className="text-white" />
          </div>
          <div>
            <span className="font-extrabold text-lg tracking-tight text-white block leading-none">
              AIGuard AI
            </span>
            <span className="text-[10px] text-slate-500 font-bold uppercase tracking-wider block" style={{ marginTop: '2px' }}>
              Multimodal Detection System
            </span>
          </div>
        </div>

        {/* Nav Links */}
        <div className="flex items-center gap-2">
          <NavLink
            to="/"
            end
            className={({ isActive }) =>
              `flex items-center gap-2 rounded-xl text-sm font-semibold transition-all ${
                isActive
                  ? 'bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 shadow-inner'
                  : 'text-slate-400 hover:text-slate-200 border border-transparent'
              }`
            }
            style={{ padding: '0.625rem 1rem' }}
          >
            <ScanFace size={16} />
            <span className="hidden sm:inline">Detection</span>
          </NavLink>

          <NavLink
            to="/history"
            className={({ isActive }) =>
              `flex items-center gap-2 rounded-xl text-sm font-semibold transition-all ${
                isActive
                  ? 'bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 shadow-inner'
                  : 'text-slate-400 hover:text-slate-200 border border-transparent'
              }`
            }
            style={{ padding: '0.625rem 1rem' }}
          >
            <History size={16} />
            <span className="hidden sm:inline">History</span>
          </NavLink>

          <NavLink
            to="/evaluate"
            className={({ isActive }) =>
              `flex items-center gap-2 rounded-xl text-sm font-semibold transition-all ${
                isActive
                  ? 'bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 shadow-inner'
                  : 'text-slate-400 hover:text-slate-200 border border-transparent'
              }`
            }
            style={{ padding: '0.625rem 1rem' }}
          >
            <BarChart3 size={16} />
            <span className="hidden sm:inline">Evaluate</span>
          </NavLink>

          <NavLink
            to="/report"
            className={({ isActive }) =>
              `flex items-center gap-2 rounded-xl text-sm font-semibold transition-all ${
                isActive
                  ? 'bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 shadow-inner'
                  : 'text-slate-400 hover:text-slate-200 border border-transparent'
              }`
            }
            style={{ padding: '0.625rem 1rem' }}
          >
            <FileBarChart size={16} />
            <span className="hidden sm:inline">Report</span>
          </NavLink>
        </div>
      </div>
    </nav>
  );
};

function App() {
  return (
    <Router>
      <div className="min-h-screen w-full bg-slate-950 text-slate-100 font-sans antialiased relative">
        {/* Decorative background glows */}
        <div
          className="absolute rounded-full blur-3xl pointer-events-none"
          style={{ top: 0, left: '20%', width: '30rem', height: '30rem', background: 'rgba(99, 102, 241, 0.05)' }}
        />
        <div
          className="absolute rounded-full blur-3xl pointer-events-none"
          style={{ bottom: 0, right: '20%', width: '30rem', height: '30rem', background: 'rgba(34, 211, 238, 0.04)' }}
        />

        <Navbar />

        <main className="w-full">
          <Routes>
            <Route path="/" element={<UploadPage />} />
            <Route path="/result" element={<ResultPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/evaluate" element={<EvaluatePage />} />
            <Route path="/report" element={<ReportPage />} />
          </Routes>
        </main>

        <footer
          className="border-t border-slate-800/50 text-center text-xs text-slate-500"
          style={{ padding: '2rem 1.5rem' }}
        >
          <p>&copy; 2026 AIGuard AI Detection System • B.Tech Final Year Project</p>
        </footer>
      </div>
    </Router>
  );
}

export default App;
