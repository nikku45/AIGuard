import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Upload, FileText, ImageIcon, Video, ArrowRight, ShieldCheck } from 'lucide-react';
import useDetectionStore from '../store/useDetectionStore';
import { detectText, detectImage, detectVideo } from '../api/client';

const UploadPage = () => {
  const [mode, setMode] = useState('text');
  const [inputText, setInputText] = useState('');
  const [file, setFile] = useState(null);
  const { isLoading, setLoading, setResult, setError, addToHistory } = useDetectionStore();
  const navigate = useNavigate();

  const handleModeChange = (newMode) => {
    setMode(newMode);
    setFile(null);
    setInputText('');
  };

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) setFile(selectedFile);
  };

  const handleAnalyze = async () => {
    setLoading(true);
    try {
      let response;
      if (mode === 'text') {
        response = await detectText(inputText || "Sample text for analysis...");
      } else if (mode === 'image') {
        if (!file) throw new Error("Please select an image file");
        response = await detectImage(file);
      } else {
        if (!file) throw new Error("Please select a video file");
        response = await detectVideo(file);
      }

      const resultData = response.data;
      setResult(resultData);
      addToHistory({
        id: Date.now(),
        timestamp: new Date().toISOString(),
        modality: mode,
        filename: file ? file.name : 'Pasted Text',
        label: resultData.label,
        confidence: resultData.ai_probability
      });
      navigate('/result');
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    }
  };

  return (
    <div className="page-container-wide flex flex-col items-center w-full">
      {/* Hero Section */}
      <div className="w-full flex flex-col items-center text-center" style={{ marginBottom: '3.5rem' }}>
        <h1
          className="font-extrabold gradient-text tracking-tight text-center w-full block"
          style={{ fontSize: 'clamp(2rem, 5vw, 3.5rem)', marginBottom: '1.5rem', lineHeight: 1.15, textAlign: 'center' }}
        >
          Multimodal AI Content Detection
        </h1>
        <p
          className="text-slate-400 max-w-3xl mx-auto leading-relaxed text-center"
          style={{ fontSize: '1.125rem', textAlign: 'center' }}
        >
          Verify the authenticity of your content using state-of-the-art{' '}
          <span className="text-indigo-400 font-semibold">DeBERTa-v3-Large</span> and{' '}
          <span className="text-purple-400 font-semibold">Vision Transformers (ViT)</span>.
        </p>
      </div>

      {/* Mode Toggle */}
      <div className="glass flex items-center justify-center max-w-xl w-full mx-auto" style={{ padding: '6px', marginBottom: '2.5rem' }}>
        <button
          onClick={() => handleModeChange('text')}
          className={`flex-1 rounded-2xl flex items-center justify-center gap-2.5 transition-all ${
            mode === 'text'
              ? 'bg-indigo-500 text-white shadow-lg shadow-indigo-500/20'
              : 'text-slate-400 hover:text-white'
          }`}
          style={{ padding: '0.875rem 1.5rem' }}
        >
          <FileText size={18} />
          <span className="font-semibold text-sm">Text Analysis</span>
        </button>
        <button
          onClick={() => handleModeChange('image')}
          className={`flex-1 rounded-2xl flex items-center justify-center gap-2.5 transition-all ${
            mode === 'image'
              ? 'bg-indigo-500 text-white shadow-lg shadow-indigo-500/20'
              : 'text-slate-400 hover:text-white'
          }`}
          style={{ padding: '0.875rem 1.5rem' }}
        >
          <ImageIcon size={18} />
          <span className="font-semibold text-sm">Image Analysis</span>
        </button>
        <button
          onClick={() => handleModeChange('video')}
          className={`flex-1 rounded-2xl flex items-center justify-center gap-2.5 transition-all ${
            mode === 'video'
              ? 'bg-indigo-500 text-white shadow-lg shadow-indigo-500/20'
              : 'text-slate-400 hover:text-white'
          }`}
          style={{ padding: '0.875rem 1.5rem' }}
        >
          <Video size={18} />
          <span className="font-semibold text-sm">Video Analysis</span>
        </button>
      </div>

      {/* Main Input Card */}
      <div className="glass-card shadow-2xl w-full max-w-6xl" style={{ padding: 'clamp(2rem, 3vw, 3rem)', minHeight: '380px', display: 'flex', flexDirection: 'column' }}>
        {mode === 'text' ? (
          <textarea
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Paste your paragraph or document text here (minimum 50 words recommended for highly accurate statistical calculations)..."
            className="w-full bg-slate-900/50 border border-slate-700/40 rounded-2xl text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-indigo-500/60 focus:ring-1 focus:ring-indigo-500/30 transition-all resize-none leading-relaxed"
            style={{ height: '320px', padding: '1.5rem', fontSize: '1rem' }}
          />
        ) : (
          <div
            className="flex-1 flex flex-col items-center justify-center border-2 border-dashed border-slate-700/50 rounded-2xl hover:border-indigo-500/40 hover:bg-indigo-500/[0.02] transition-all cursor-pointer group relative"
            style={{ padding: 'clamp(3rem, 5vw, 6rem) 2rem' }}
          >
            <input
              type="file"
              className="absolute inset-0 opacity-0 cursor-pointer"
              onChange={handleFileChange}
              accept={mode === 'image' ? 'image/*' : 'video/*'}
            />
            <div
              className="bg-slate-800/60 rounded-2xl flex items-center justify-center group-hover:scale-110 transition-transform border border-slate-700/30 shadow-lg"
              style={{ width: '5rem', height: '5rem', marginBottom: '1.5rem' }}
            >
              {mode === 'image'
                ? <ImageIcon className="text-indigo-400" size={36} />
                : <Video className="text-purple-400" size={36} />}
            </div>
            <p className="text-slate-200 font-bold text-xl tracking-tight">
              {file ? file.name : `Click or drag your ${mode} file to upload`}
            </p>
            <p className="text-slate-500 text-sm" style={{ marginTop: '0.75rem' }}>
              Supported formats: {mode === 'image' ? 'JPEG, PNG, WEBP (Max 10MB)' : 'MP4, AVI, MOV (Max 50MB)'}
            </p>
          </div>
        )}

        {/* Footer bar */}
        <div
          className="flex flex-col sm:flex-row items-center justify-between border-t border-slate-800/40"
          style={{ marginTop: '2rem', paddingTop: '1.5rem', gap: '1.5rem' }}
        >
          <div className="flex items-center gap-2.5 text-slate-500 text-xs">
            <ShieldCheck size={16} className="text-emerald-500" />
            <span className="font-medium">Encrypted SSL secure pipeline. Uploaded media is analyzed in memory and immediately discarded.</span>
          </div>
          <button
            onClick={handleAnalyze}
            disabled={isLoading || (mode === 'text' && !inputText) || (mode !== 'text' && !file)}
            className="btn-primary shrink-0"
            style={{ minWidth: '200px' }}
          >
            {isLoading ? (
              <div className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
            ) : (
              <>
                <span className="font-bold tracking-wide">Analyze Content</span>
                <ArrowRight size={18} />
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
};

export default UploadPage;
