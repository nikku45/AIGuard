import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Trash2, FileText, ImageIcon, Video, Calendar, ChevronRight, Search, Info } from 'lucide-react';
import useDetectionStore from '../store/useDetectionStore';
import { getHistory, deleteHistoryRecord, clearHistory as clearHistoryApi } from '../api/client';

const HistoryPage = () => {
  const navigate = useNavigate();
  const { history, setHistory, setResult } = useDetectionStore();
  const [searchTerm, setSearchTerm] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Fetch history from SQLite database on mount
  useEffect(() => {
    const fetchHistory = async () => {
      try {
        setLoading(true);
        const response = await getHistory();
        setHistory(response.data);
      } catch (err) {
        console.error("Failed to load history:", err);
        setError("Could not retrieve logs from the server. Running in offline/cache mode.");
      } finally {
        setLoading(false);
      }
    };
    fetchHistory();
  }, [setHistory]);

  const handleClearHistory = async (e) => {
    e.stopPropagation();
    if (window.confirm("Are you sure you want to purge all scanned history logs? This cannot be undone.")) {
      try {
        await clearHistoryApi();
        setHistory([]);
      } catch (err) {
        alert("Failed to clear history from database.");
      }
    }
  };

  const handleDeleteItem = async (e, id) => {
    e.stopPropagation();
    if (window.confirm("Delete this scanned history entry?")) {
      try {
        await deleteHistoryRecord(id);
        setHistory(history.filter(item => item.id !== id));
      } catch (err) {
        alert("Failed to delete log entry from database.");
      }
    }
  };

  const handleViewResult = (item) => {
    setResult(item);
    navigate('/result');
  };

  const getIcon = (modality) => {
    switch (modality) {
      case 'text': return <FileText size={18} className="text-indigo-400" />;
      case 'image': return <ImageIcon size={18} className="text-purple-400" />;
      case 'video': return <Video size={18} className="text-pink-400" />;
      default: return <FileText size={18} />;
    }
  };

  const formatDate = (isoString) => {
    if (!isoString) return 'Date unknown';
    const date = new Date(isoString);
    return date.toLocaleDateString('en-US', {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      hour12: true
    });
  };

  const filteredHistory = history.filter(item =>
    item.filename?.toLowerCase().includes(searchTerm.toLowerCase()) ||
    item.label?.toLowerCase().includes(searchTerm.toLowerCase()) ||
    item.modality?.toLowerCase().includes(searchTerm.toLowerCase())
  );

  return (
    <div className="page-container">
      {/* Title block */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: '1.5rem', marginBottom: '3rem' }}>
        <div>
          <h1 className="font-extrabold text-white tracking-tight" style={{ fontSize: 'clamp(1.75rem, 3vw, 2.25rem)', marginBottom: '0.75rem' }}>
            Detection History Logs
          </h1>
          <p className="text-slate-400 text-sm" style={{ maxWidth: '36rem' }}>
            Review previous multimodal content scans saved in the local SQLite database. Click any row to view its detailed explainability charts.
          </p>
        </div>

        {history.length > 0 && (
          <button
            onClick={handleClearHistory}
            className="flex items-center gap-2 border border-red-500/20 bg-red-500/5 text-red-400 hover:bg-red-500/10 transition-all text-xs font-bold uppercase tracking-wider shrink-0"
            style={{ padding: '0.625rem 1rem', borderRadius: '0.75rem' }}
          >
            <Trash2 size={14} />
            Purge All Logs
          </button>
        )}
      </div>

      {/* Error banner */}
      {error && (
        <div className="flex items-center gap-3 bg-indigo-500/5 border border-indigo-500/10" style={{ marginBottom: '2rem', padding: '1rem', borderRadius: '1rem' }}>
          <Info size={18} className="text-indigo-400 shrink-0" />
          <p className="text-xs text-slate-400">{error}</p>
        </div>
      )}

      {/* Search bar */}
      {history.length > 0 && (
        <div className="relative" style={{ marginBottom: '2rem' }}>
          <span className="absolute inset-y-0 left-0 flex items-center pointer-events-none text-slate-500" style={{ paddingLeft: '1rem' }}>
            <Search size={18} />
          </span>
          <input
            type="text"
            placeholder="Search by file name, modality type, or classification label..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full bg-slate-900/40 hover:bg-slate-900/60 border border-slate-800/80 text-sm text-slate-200 placeholder-slate-500 focus:outline-none focus:border-indigo-500/50 focus:ring-1 focus:ring-indigo-500/30 transition-all font-sans"
            style={{ borderRadius: '1rem', padding: '0.875rem 1rem 0.875rem 2.75rem' }}
          />
        </div>
      )}

      {/* Content */}
      {loading ? (
        <div className="flex flex-col items-center justify-center gap-4" style={{ padding: '5rem 0' }}>
          <div className="border-4 border-indigo-500/20 border-t-indigo-500 rounded-full animate-spin" style={{ width: '2.5rem', height: '2.5rem' }} />
          <p className="text-slate-500 text-sm font-medium">Fetching database records...</p>
        </div>
      ) : filteredHistory.length === 0 ? (
        <div className="glass-card flex flex-col items-center justify-center text-center" style={{ padding: '4rem 2rem' }}>
          <div className="bg-slate-900/50 flex items-center justify-center border border-slate-800" style={{ width: '5rem', height: '5rem', borderRadius: '1.5rem', marginBottom: '1.5rem' }}>
            <Calendar size={32} className="text-slate-600" />
          </div>
          <h3 className="text-xl font-bold text-slate-300" style={{ marginBottom: '0.75rem' }}>
            {searchTerm ? 'No matching logs' : 'No History Logged'}
          </h3>
          <p className="text-slate-500 max-w-sm mx-auto text-sm leading-relaxed">
            {searchTerm
              ? `We couldn't find any results matching "${searchTerm}". Try resetting your filter.`
              : 'Analyze text files, images, or videos on the main detection screen. The results will automatically persist here.'}
          </p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          {filteredHistory.map((item) => {
            const isAi = item.label.toLowerCase().includes('ai');
            const percent = Math.round(item.confidence * 100);

            return (
              <div
                key={item.id}
                onClick={() => handleViewResult(item)}
                className="glass-card flex flex-col sm:flex-row items-center group hover:bg-slate-900/20 cursor-pointer transition-all border border-slate-900 hover:border-slate-800"
                style={{ padding: '1.25rem 1.5rem', gap: '1.5rem' }}
              >
                {/* Modality Icon */}
                <div
                  className="bg-slate-950 flex items-center justify-center shrink-0 border border-slate-900 group-hover:border-indigo-500/30 transition-colors"
                  style={{ width: '3rem', height: '3rem', borderRadius: '0.75rem' }}
                >
                  {getIcon(item.modality)}
                </div>

                {/* Text Metadata */}
                <div className="flex-1 min-w-0 text-center sm:text-left">
                  <h4 className="font-semibold text-slate-200 truncate group-hover:text-white transition-colors" style={{ marginBottom: '0.25rem' }}>
                    {item.filename}
                  </h4>
                  <p className="text-slate-500 flex items-center justify-center sm:justify-start gap-2 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>
                    <Calendar size={11} />
                    {formatDate(item.timestamp)}
                    <span className="bg-slate-900 border border-slate-800/80" style={{ fontSize: '8px', padding: '2px 6px', borderRadius: '6px' }}>
                      {item.modality}
                    </span>
                  </p>
                </div>

                {/* Performance Indicators */}
                <div className="flex items-center w-full sm:w-auto justify-between sm:justify-end shrink-0" style={{ gap: '2rem' }}>
                  <div className="text-right">
                    <span className={`text-xs font-bold uppercase tracking-widest ${isAi ? 'text-red-400' : 'text-emerald-400'}`}>
                      {item.label}
                    </span>
                    <div className="bg-slate-900 overflow-hidden border border-slate-800/60" style={{ width: '6rem', height: '0.375rem', borderRadius: '9999px', marginTop: '0.5rem' }}>
                      <div
                        className={`h-full rounded-full transition-all ${isAi ? 'bg-red-500' : 'bg-emerald-500'}`}
                        style={{ width: `${percent}%` }}
                      />
                    </div>
                  </div>

                  <button
                    onClick={(e) => handleDeleteItem(e, item.id)}
                    className="border border-slate-900 hover:border-red-500/20 bg-slate-950/40 text-slate-600 hover:text-red-400 hover:bg-red-500/5 transition-all shrink-0"
                    title="Delete log entry"
                    style={{ padding: '0.625rem', borderRadius: '0.75rem' }}
                  >
                    <Trash2 size={15} />
                  </button>

                  <ChevronRight size={18} className="text-slate-800 group-hover:text-slate-400 transition-colors hidden sm:block" />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

export default HistoryPage;
