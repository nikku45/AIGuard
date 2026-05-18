import React from 'react';
import { Link, useLocation } from 'react-router-dom';

const Navbar = () => {
  const location = useLocation();

  const isActive = (path) => location.pathname === path;

  return (
    <nav className="fixed top-0 left-0 right-0 z-50 px-6 py-4">
      <div className="max-w-7xl mx-auto glass px-6 py-3 flex items-center justify-between">
        <Link to="/" className="flex items-center gap-2">
          <div className="w-8 h-8 bg-gradient-to-br from-indigo-500 to-purple-600 rounded-lg flex items-center justify-center font-bold text-white shadow-lg shadow-indigo-500/20">
            A
          </div>
          <span className="font-bold text-xl tracking-tight hidden sm:block">
            AI<span className="text-indigo-400">Detector</span>
          </span>
        </Link>

        <div className="flex items-center gap-6">
          <Link 
            to="/" 
            className={`text-sm font-medium transition-colors ${isActive('/') ? 'text-indigo-400' : 'text-slate-300 hover:text-white'}`}
          >
            Detect
          </Link>
          <Link 
            to="/history" 
            className={`text-sm font-medium transition-colors ${isActive('/history') ? 'text-indigo-400' : 'text-slate-300 hover:text-white'}`}
          >
            History
          </Link>
          <div className="h-4 w-[1px] bg-slate-700" />
          <button className="text-xs bg-slate-800/50 hover:bg-slate-800 px-3 py-1.5 rounded-full border border-slate-700/50 transition-all text-slate-400">
            v1.0 MVP
          </button>
        </div>
      </div>
    </nav>
  );
};

export default Navbar;
