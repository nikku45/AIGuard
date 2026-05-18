import React from 'react';
import { Link, Navigate } from 'react-router-dom';
import { ArrowLeft, RefreshCw, AlertCircle, Info, Download, ShieldCheck, HelpCircle } from 'lucide-react';
import useDetectionStore from '../store/useDetectionStore';

// ─── SHAP horizontal bar chart component ─────────────────────────────────────
const SHAPChart = ({ features }) => {
  if (!features || features.length === 0) return null;

  const cleanFeatures = features
    .filter(f => f.token && !['<s>', '</s>', '<pad>', ' ', '\n', 'Ġ'].includes(f.token.trim()))
    .map(f => ({
      ...f,
      token: f.token.replace('Ġ', '').trim()
    }))
    .filter(f => f.token.length > 0)
    .sort((a, b) => Math.abs(b.score) - Math.abs(a.score))
    .slice(0, 10);

  if (cleanFeatures.length === 0) return null;

  const maxVal = Math.max(...cleanFeatures.map(f => Math.abs(f.score)), 0.001);

  return (
    <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)' }}>
      <div className="flex items-center gap-2" style={{ marginBottom: '1rem' }}>
        <Info size={18} className="text-indigo-400" />
        <h3 className="text-lg font-bold text-white">XAI Token-Level Attribution (SHAP)</h3>
      </div>
      <p className="text-slate-400 text-xs leading-relaxed" style={{ marginBottom: '1.5rem' }}>
        Shapley values reflect how much each word contributed to the decision.{' '}
        <span className="text-red-400 font-semibold">Red bars</span> push the model toward 'AI-Generated', while{' '}
        <span className="text-emerald-400 font-semibold">Green bars</span> represent authentic human patterns.
      </p>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.875rem' }}>
        {cleanFeatures.map((feat, index) => {
          const percentage = Math.min((Math.abs(feat.score) / maxVal) * 100, 100);
          const isAiAttribution = feat.score > 0;

          return (
            <div key={index} className="flex items-center" style={{ gap: '1rem' }}>
              <div className="text-right truncate text-sm font-semibold text-slate-300" style={{ width: '6rem' }}>
                "{feat.token}"
              </div>
              <div
                className="flex-grow relative overflow-hidden border border-slate-800/50"
                style={{ height: '1.75rem', background: 'rgba(15, 23, 42, 0.6)', borderRadius: '0.5rem' }}
              >
                <div
                  className={`h-full rounded-md transition-all duration-1000 ease-out absolute ${
                    isAiAttribution
                      ? 'bg-gradient-to-r from-red-500/20 to-red-500'
                      : 'bg-gradient-to-l from-emerald-500/20 to-emerald-500'
                  }`}
                  style={{
                    width: `${percentage / 2}%`,
                    left: isAiAttribution ? '50%' : 'auto',
                    right: !isAiAttribution ? '50%' : 'auto'
                  }}
                />
                <div className="absolute inset-0 flex items-center justify-between text-slate-400 pointer-events-none" style={{ padding: '0 0.75rem', fontSize: '10px', fontWeight: 700 }}>
                  <span>{isAiAttribution ? '' : `${feat.score.toFixed(4)}`}</span>
                  <span>{isAiAttribution ? `+${feat.score.toFixed(4)}` : ''}</span>
                </div>
              </div>
            </div>
          );
        })}
      </div>
      <div
        className="flex justify-between items-center text-slate-500 font-bold uppercase tracking-wider"
        style={{ marginTop: '1.25rem', padding: '0 0.5rem', fontSize: '10px' }}
      >
        <span>← Supports Human Author</span>
        <span>Neutral</span>
        <span>Supports AI Generator →</span>
      </div>
    </div>
  );
};

// ─── Visual heatmap overlay for ViT ──────────────────────────────────────────
const GradCAMOverlay = ({ gradcamB64 }) => {
  if (!gradcamB64) return null;

  return (
    <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)' }}>
      <div className="flex items-center gap-2" style={{ marginBottom: '1rem' }}>
        <Info size={18} className="text-purple-400" />
        <h3 className="text-lg font-bold text-white">ViT Attention Mapping (Grad-CAM)</h3>
      </div>
      <p className="text-slate-400 text-xs leading-relaxed" style={{ marginBottom: '1.5rem' }}>
        Model attention heatmap overlaid on the image.{' '}
        <span className="text-red-400 font-semibold">Red pixels</span> highlight the texture patterns, micro-artifacts, and edges that the Vision Transformer focused on.
      </p>

      <div
        className="flex flex-col items-center justify-center bg-slate-950/40 border border-slate-900 max-w-lg mx-auto overflow-hidden"
        style={{ padding: '0.75rem', borderRadius: '1rem' }}
      >
        <img
          src={`data:image/jpeg;base64,${gradcamB64}`}
          alt="ViT Attention Heatmap Overlay"
          className="w-full h-auto object-contain border border-slate-800 shadow-xl"
          style={{ borderRadius: '0.75rem' }}
        />
        <div
          className="font-bold text-slate-500 uppercase tracking-widest flex items-center gap-1.5"
          style={{ marginTop: '0.75rem', fontSize: '10px' }}
        >
          <span className="rounded-full bg-red-500 animate-pulse" style={{ width: '10px', height: '10px' }}></span>
          Attention Heatmap overlay — jet colormap
        </div>
      </div>
    </div>
  );
};

// ─── Linguistic Signal Cards ─────────────────────────────────────────────────
const SignalCards = ({ type, probability, signals }) => {
  const percent = Math.round(probability * 100);

  if (type !== 'text' || !signals) {
    return (
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: '1.25rem' }}>
        <div className="glass-card" style={{ padding: '1.5rem' }}>
          <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Primary Signal</span>
          <h4 className="text-lg font-bold text-slate-200" style={{ marginTop: '0.5rem', marginBottom: '0.5rem' }}>Model Score</h4>
          <p className="text-xs text-slate-400 leading-relaxed">
            Confidence level calculated directly by our deep neural network.
          </p>
          <div className="text-3xl font-extrabold text-indigo-400" style={{ marginTop: '1rem' }}>{percent}%</div>
        </div>

        <div className="glass-card" style={{ padding: '1.5rem' }}>
          <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Processing Mode</span>
          <h4 className="text-lg font-bold text-slate-200" style={{ marginTop: '0.5rem', marginBottom: '0.5rem' }}>Modality Pipeline</h4>
          <p className="text-xs text-slate-400 leading-relaxed">
            {type === 'image'
              ? 'Vision Transformer running at full 224x224 patch attention inference.'
              : 'OpenCV Frame extraction with aggregated probability weighting.'}
          </p>
          <div className="text-xs font-bold text-indigo-300 uppercase tracking-wider" style={{ marginTop: '1rem' }}>
            {type === 'image' ? 'ViT-Base Architecture' : 'CV2 Temporal Pipeline'}
          </div>
        </div>
      </div>
    );
  }

  const { perplexity, burstiness } = signals;

  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1.25rem' }}>
      {/* Card 1: Model Score */}
      <div className="glass-card" style={{ padding: '1.5rem', borderLeft: '4px solid #6366f1' }}>
        <span className="text-indigo-400 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Signal I</span>
        <h4 className="text-base font-bold text-slate-200" style={{ marginTop: '0.5rem', marginBottom: '0.375rem' }}>
          Model Confidence
        </h4>
        <p style={{ fontSize: '11px' }} className="text-slate-400 leading-normal">
          Neural networks look for fine-grained statistical tokens typical of GPT/Claude patterns.
        </p>
        <div style={{ marginTop: '1rem' }}>
          <div className="text-2xl font-extrabold text-white">{percent}%</div>
          <span className="text-indigo-300 font-semibold uppercase tracking-wider" style={{ fontSize: '9px' }}>
            {percent >= 70 ? 'High AI Probability' : percent >= 40 ? 'Mixed Signs' : 'Human Signature'}
          </span>
        </div>
      </div>

      {/* Card 2: Perplexity */}
      <div className="glass-card" style={{ padding: '1.5rem', borderLeft: '4px solid #22d3ee' }}>
        <span className="text-cyan-400 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Signal II</span>
        <h4 className="text-base font-bold text-slate-200" style={{ marginTop: '0.5rem', marginBottom: '0.375rem' }}>Perplexity Score</h4>
        <p style={{ fontSize: '11px' }} className="text-slate-400 leading-normal">
          Measures vocabulary surprise/entropy. Generative AI produces highly predictable, low perplexity writing.
        </p>
        <div style={{ marginTop: '1rem' }}>
          <div className="text-2xl font-extrabold text-white">{perplexity.toFixed(1)}</div>
          <span className={`font-semibold uppercase tracking-wider ${perplexity < 30.0 ? 'text-red-400' : 'text-emerald-400'}`} style={{ fontSize: '9px' }}>
            {perplexity < 30.0 ? 'Predictable (AI-like)' : 'High Entropy (Human)'}
          </span>
        </div>
      </div>

      {/* Card 3: Burstiness */}
      <div className="glass-card" style={{ padding: '1.5rem', borderLeft: '4px solid #a855f7' }}>
        <span className="text-purple-400 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Signal III</span>
        <h4 className="text-base font-bold text-slate-200" style={{ marginTop: '0.5rem', marginBottom: '0.375rem' }}>Burstiness Score</h4>
        <p style={{ fontSize: '11px' }} className="text-slate-400 leading-normal">
          Measures sentence-length variance. Human text naturally mixes short and long sentences (bursty).
        </p>
        <div style={{ marginTop: '1rem' }}>
          <div className="text-2xl font-extrabold text-white">{burstiness.toFixed(1)}</div>
          <span className={`font-semibold uppercase tracking-wider ${burstiness < 2.0 ? 'text-red-400' : 'text-emerald-400'}`} style={{ fontSize: '9px' }}>
            {burstiness < 2.0 ? 'Uniform (AI-like)' : 'Variable (Human)'}
          </span>
        </div>
      </div>
    </div>
  );
};

// ─── Video Timeline breakdown component ──────────────────────────────────────
const VideoTimeline = ({ details }) => {
  if (!details || !details.frame_results || details.frame_results.length === 0) return null;

  return (
    <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)' }}>
      <div className="flex items-center gap-2" style={{ marginBottom: '1rem' }}>
        <Info size={18} className="text-pink-400" />
        <h3 className="text-lg font-bold text-white">Frame-by-Frame Timeline Analysis</h3>
      </div>
      <p className="text-slate-400 text-xs leading-relaxed" style={{ marginBottom: '1.5rem' }}>
        Our CV2 frame parser extracted 1 frame per second. Below is the frame-by-frame probability timeline.
      </p>

      <div className="max-h-60 overflow-y-auto custom-scrollbar" style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', paddingRight: '0.5rem' }}>
        {details.frame_results.map((frame, index) => {
          const isAiFrame = frame.ai_probability >= 0.5;
          return (
            <div
              key={index}
              className="flex items-center bg-slate-900/40 border border-slate-800/40 hover:bg-slate-900/60 transition-colors"
              style={{ gap: '1rem', padding: '0.625rem', borderRadius: '0.75rem' }}
            >
              <span className="font-bold text-slate-500" style={{ fontSize: '10px', width: '4rem' }}>
                SEC {frame.frame_number}s
              </span>
              <div className="flex-grow overflow-hidden border border-slate-800" style={{ height: '0.625rem', background: 'rgba(2, 6, 23, 1)', borderRadius: '9999px' }}>
                <div
                  className={`h-full rounded-full transition-all ${isAiFrame ? 'bg-red-400' : 'bg-emerald-400'}`}
                  style={{ width: `${frame.ai_probability * 100}%` }}
                />
              </div>
              <div className="flex items-center justify-end gap-2" style={{ width: '6rem', textAlign: 'right' }}>
                <span className={`font-bold uppercase tracking-wider ${isAiFrame ? 'text-red-400' : 'text-emerald-400'}`} style={{ fontSize: '10px' }}>
                  {isAiFrame ? 'AI' : 'REAL'}
                </span>
                <span className="text-xs font-semibold text-slate-300">
                  {Math.round(frame.ai_probability * 100)}%
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

const ResultPage = () => {
  const { result, clearResult } = useDetectionStore();

  if (!result) return <Navigate to="/" />;

  const probability = result.ai_probability * 100;
  const isAi = result.label.toLowerCase().includes('ai');

  const getColor = () => {
    if (probability >= 70) return 'text-red-400';
    if (probability >= 40) return 'text-yellow-400';
    return 'text-emerald-400';
  };

  const getBgColor = () => {
    if (probability >= 70) return 'bg-red-500/10 border-red-500/20';
    if (probability >= 40) return 'bg-yellow-500/10 border-yellow-500/20';
    return 'bg-emerald-500/10 border-emerald-500/20';
  };

  return (
    <div className="page-container">
      {/* Back link */}
      <Link
        to="/"
        onClick={clearResult}
        className="flex items-center gap-2 text-slate-400 hover:text-white transition-colors group w-fit"
        style={{ marginBottom: '2rem' }}
      >
        <ArrowLeft size={18} className="group-hover:-translate-x-1 transition-transform" />
        <span className="font-semibold text-sm">Back to detection</span>
      </Link>

      {/* Grid layout */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr', gap: '2rem' }}>
        {/* On large screens: 2 columns */}
        <div className="lg:hidden" style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
          {/* Verdict */}
          <div className={`glass-card border ${getBgColor()}`} style={{ padding: '2rem' }}>
            <div className="flex items-center justify-between" style={{ marginBottom: '1.5rem' }}>
              <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Core Verdict</span>
              <div className={`rounded-full font-bold uppercase tracking-widest ${getColor()} border border-current opacity-70`} style={{ padding: '0.25rem 0.75rem', fontSize: '10px' }}>
                {result.type} Mode
              </div>
            </div>
            <h2 className={`font-extrabold tracking-tight ${getColor()}`} style={{ fontSize: '2.25rem', marginBottom: '1rem' }}>
              {result.label}
            </h2>
            <p className="text-slate-300 leading-relaxed text-base italic border-l-2 border-indigo-500/30" style={{ paddingLeft: '1rem', paddingTop: '0.25rem', paddingBottom: '0.25rem' }}>
              "{result.explanation}"
            </p>
          </div>

          {/* Gauge */}
          <div className="glass-card flex flex-col items-center justify-center text-center" style={{ padding: '2rem' }}>
            <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px', marginBottom: '1.5rem' }}>AI Probability Index</span>
            <div className="relative shrink-0" style={{ width: '11rem', height: '11rem', marginBottom: '1.5rem' }}>
              <svg viewBox="0 0 176 176" className="w-full h-full" style={{ transform: 'rotate(-90deg)' }}>
                <circle cx="88" cy="88" r="75" fill="transparent" stroke="currentColor" strokeWidth="8" className="text-slate-900" />
                <circle cx="88" cy="88" r="75" fill="transparent" stroke="currentColor" strokeWidth="8"
                  strokeDasharray={471} strokeDashoffset={471 - (471 * probability) / 100}
                  className={`${getColor()} transition-all duration-1000 ease-out`} />
              </svg>
              <div className="absolute inset-0 flex flex-col items-center justify-center">
                <span className="text-4xl font-extrabold text-white">{Math.round(probability)}%</span>
                <span className="text-slate-500 uppercase font-bold tracking-widest" style={{ fontSize: '9px', marginTop: '4px' }}>AI Signal</span>
              </div>
            </div>
            <p className="text-slate-500 leading-normal" style={{ fontSize: '10px', padding: '0 1rem' }}>
              Probability index representing the relative density of machine signatures vs stochastic human elements.
            </p>
          </div>

          <SignalCards type={result.type} probability={result.ai_probability} signals={result.signals} />
          {result.type === 'text' && <SHAPChart features={result.shap_features} />}
          {result.type === 'image' && <GradCAMOverlay gradcamB64={result.gradcam_b64} />}
          {result.type === 'video' && <VideoTimeline details={result.details} />}
        </div>

        {/* Desktop layout */}
        <div className="hidden lg:grid" style={{ gridTemplateColumns: '2fr 1fr', gap: '2rem' }}>
          {/* Left Column */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
            {/* Main Verdict */}
            <div className={`glass-card border ${getBgColor()}`} style={{ padding: '2rem' }}>
              <div className="flex items-center justify-between" style={{ marginBottom: '1.5rem' }}>
                <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Core Verdict</span>
                <div className={`rounded-full font-bold uppercase tracking-widest ${getColor()} border border-current opacity-70`} style={{ padding: '0.25rem 0.75rem', fontSize: '10px' }}>
                  {result.type} Mode
                </div>
              </div>
              <h2 className={`font-extrabold tracking-tight ${getColor()}`} style={{ fontSize: '2.25rem', marginBottom: '1rem' }}>
                {result.label}
              </h2>
              <p className="text-slate-300 leading-relaxed text-base italic border-l-2 border-indigo-500/30" style={{ paddingLeft: '1rem', paddingTop: '0.25rem', paddingBottom: '0.25rem' }}>
                "{result.explanation}"
              </p>
            </div>

            <SignalCards type={result.type} probability={result.ai_probability} signals={result.signals} />
            {result.type === 'text' && <SHAPChart features={result.shap_features} />}
            {result.type === 'image' && <GradCAMOverlay gradcamB64={result.gradcam_b64} />}
            {result.type === 'video' && <VideoTimeline details={result.details} />}
          </div>

          {/* Right Column */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
            {/* Gauge */}
            <div className="glass-card flex flex-col items-center justify-center text-center" style={{ padding: '2rem' }}>
              <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px', marginBottom: '1.5rem' }}>AI Probability Index</span>
              <div className="relative shrink-0" style={{ width: '11rem', height: '11rem', marginBottom: '1.5rem' }}>
                <svg viewBox="0 0 176 176" className="w-full h-full" style={{ transform: 'rotate(-90deg)' }}>
                  <circle cx="88" cy="88" r="75" fill="transparent" stroke="currentColor" strokeWidth="8" className="text-slate-900" />
                  <circle cx="88" cy="88" r="75" fill="transparent" stroke="currentColor" strokeWidth="8"
                    strokeDasharray={471} strokeDashoffset={471 - (471 * probability) / 100}
                    className={`${getColor()} transition-all duration-1000 ease-out`} />
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center">
                  <span className="text-4xl font-extrabold text-white">{Math.round(probability)}%</span>
                  <span className="text-slate-500 uppercase font-bold tracking-widest" style={{ fontSize: '9px', marginTop: '4px' }}>AI Signal</span>
                </div>
              </div>
              <p className="text-slate-500 leading-normal" style={{ fontSize: '10px', padding: '0 1rem' }}>
                Probability index representing the relative density of machine signatures vs stochastic human elements.
              </p>
            </div>

            {/* Metadata */}
            <div className="glass-card" style={{ padding: '1.5rem' }}>
              <h4 className="text-sm font-bold text-white flex items-center gap-2 border-b border-slate-900" style={{ marginBottom: '1rem', paddingBottom: '0.75rem' }}>
                <HelpCircle size={16} className="text-indigo-400" />
                Technical Metadata
              </h4>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.875rem' }} className="text-xs text-slate-400">
                <div className="flex justify-between">
                  <span>Model Pipeline</span>
                  <span className="font-semibold text-slate-200">
                    {result.type === 'text' ? 'DeBERTa-v3-Large' : result.type === 'image' ? 'Vision Transformer (ViT)' : 'CV2 frame-image cascade'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>Device target</span>
                  <span className="font-semibold text-indigo-400 uppercase tracking-widest">CUDA/CPU Cache</span>
                </div>
                <div className="flex justify-between">
                  <span>Verification Scope</span>
                  <span className="font-semibold text-slate-200">
                    {result.type === 'text' ? 'Sub-word statistical tokens' : 'Attention patch maps'}
                  </span>
                </div>
              </div>
            </div>

            {/* Actions */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              <button
                onClick={() => window.print()}
                className="w-full flex items-center justify-center gap-2 border border-slate-800 bg-slate-900/30 hover:bg-slate-900/60 text-slate-300 text-sm font-semibold transition-all hover:scale-[1.02]"
                style={{ padding: '0.75rem', borderRadius: '0.75rem' }}
              >
                <Download size={16} />
                Export PDF Report
              </button>
              <Link
                to="/"
                onClick={clearResult}
                className="w-full flex items-center justify-center gap-2 btn-primary text-sm font-semibold transition-all"
              >
                <RefreshCw size={16} />
                Scan Another File
              </Link>
            </div>

            {/* Disclaimer */}
            <div className="border border-indigo-500/10" style={{ padding: '1.25rem', background: 'rgba(99, 102, 241, 0.03)', borderRadius: '1rem' }}>
              <div className="flex gap-3">
                <AlertCircle size={16} className="text-indigo-400 shrink-0" style={{ marginTop: '2px' }} />
                <p className="text-slate-400 leading-normal" style={{ fontSize: '10px' }}>
                  <strong className="text-indigo-400 font-bold block" style={{ marginBottom: '4px' }}>FYP Evaluation Note:</strong>
                  This AI detector computes complex mathematical attributions. It should be presented as a robust screening aid, not as absolute legal evidence. Human review is recommended.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ResultPage;
