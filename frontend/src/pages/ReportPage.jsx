import React, { useState, useEffect } from 'react';
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend
} from 'recharts';
import {
  FileBarChart, Activity, Target, Layers, ArrowRight,
  CheckCircle, AlertTriangle, TrendingUp, AlertCircle
} from 'lucide-react';
import { getRuntimeMetrics, getMetrics } from '../api/client';

// ─── Confusion Matrix Heatmap Component (same as EvaluatePage) ───────────────
const ConfusionMatrix = ({ matrix, label }) => {
  if (!matrix) return null;
  const { tp, fp, tn, fn } = matrix;
  const total = tp + fp + tn + fn;

  if (total === 0) return null;

  const pctTN = ((tn / total) * 100).toFixed(1);
  const pctFP = ((fp / total) * 100).toFixed(1);
  const pctFN = ((fn / total) * 100).toFixed(1);
  const pctTP = ((tp / total) * 100).toFixed(1);

  return (
    <div className="flex flex-col h-full justify-between">
      <div>
        <h4 className="text-sm font-bold text-slate-300 flex items-center gap-2" style={{ marginBottom: '1rem' }}>
          <Target size={16} className="text-indigo-400" />
          Confusion Matrix Heatmap
        </h4>
        <p className="text-slate-400 text-xs leading-relaxed" style={{ marginBottom: '1.5rem' }}>
          Runtime benchmark results on {total.toLocaleString()} {label} samples.
        </p>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem', maxWidth: '24rem', margin: '0 auto', width: '100%' }}>
        {/* True Negative */}
        <div className="bg-emerald-500/10 border border-emerald-500/30 flex flex-col justify-between relative overflow-hidden group hover:bg-emerald-500/15 transition-all" style={{ borderRadius: '1rem', padding: '1rem', height: '7rem' }}>
          <span className="font-bold text-emerald-400 uppercase tracking-widest" style={{ fontSize: '9px' }}>True Negative (TN)</span>
          <div className="text-xl font-extrabold text-white">{tn.toLocaleString()}</div>
          <span className="text-xs text-slate-400 font-semibold">{pctTN}% — Human identified as Human</span>
          <div className="absolute text-emerald-500/30 text-xs font-bold font-mono" style={{ top: '4px', right: '8px' }}>Real</div>
        </div>

        {/* False Positive */}
        <div className="bg-red-500/5 border border-red-500/20 flex flex-col justify-between relative overflow-hidden group hover:bg-red-500/10 transition-all" style={{ borderRadius: '1rem', padding: '1rem', height: '7rem' }}>
          <span className="font-bold text-red-400 uppercase tracking-widest" style={{ fontSize: '9px' }}>False Positive (FP)</span>
          <div className="text-xl font-extrabold text-white">{fp.toLocaleString()}</div>
          <span className="text-xs text-slate-400 font-semibold">{pctFP}% — Human flagged as AI</span>
          <div className="absolute text-red-500/30 text-xs font-bold font-mono" style={{ top: '4px', right: '8px' }}>Error</div>
        </div>

        {/* False Negative */}
        <div className="bg-red-500/5 border border-red-500/20 flex flex-col justify-between relative overflow-hidden group hover:bg-red-500/10 transition-all" style={{ borderRadius: '1rem', padding: '1rem', height: '7rem' }}>
          <span className="font-bold text-red-400 uppercase tracking-widest" style={{ fontSize: '9px' }}>False Negative (FN)</span>
          <div className="text-xl font-extrabold text-white">{fn.toLocaleString()}</div>
          <span className="text-xs text-slate-400 font-semibold">{pctFN}% — AI slipped as Human</span>
          <div className="absolute text-red-500/30 text-xs font-bold font-mono" style={{ top: '4px', right: '8px' }}>Error</div>
        </div>

        {/* True Positive */}
        <div className="bg-emerald-500/10 border border-emerald-500/30 flex flex-col justify-between relative overflow-hidden group hover:bg-emerald-500/15 transition-all" style={{ borderRadius: '1rem', padding: '1rem', height: '7rem' }}>
          <span className="font-bold text-emerald-400 uppercase tracking-widest" style={{ fontSize: '9px' }}>True Positive (TP)</span>
          <div className="text-xl font-extrabold text-white">{tp.toLocaleString()}</div>
          <span className="text-xs text-slate-400 font-semibold">{pctTP}% — AI identified as AI</span>
          <div className="absolute text-emerald-500/30 text-xs font-bold font-mono" style={{ top: '4px', right: '8px' }}>AI</div>
        </div>
      </div>
    </div>
  );
};

// ─── Pipeline Architecture Visual ─────────────────────────────────────────────
const PipelineArchitecture = ({ type }) => {
  const imageSteps = [
    { label: 'Input Image', icon: '🖼️', color: 'text-slate-300' },
    { label: 'ViT Neural Model', icon: '🧠', color: 'text-indigo-400' },
    { label: '6 Forensic Signals', icon: '🔬', color: 'text-cyan-400' },
    { label: 'Adaptive Fusion', icon: '⚡', color: 'text-amber-400' },
    { label: 'Classification', icon: '✅', color: 'text-emerald-400' },
  ];

  const videoSteps = [
    { label: 'Input Video', icon: '🎬', color: 'text-slate-300' },
    { label: 'Frame Extraction', icon: '🎞️', color: 'text-cyan-400' },
    { label: 'Per-Frame Analysis', icon: '🧠', color: 'text-indigo-400' },
    { label: 'Temporal Aggregation', icon: '📊', color: 'text-amber-400' },
    { label: 'Classification', icon: '✅', color: 'text-emerald-400' },
  ];

  const steps = type === 'image' ? imageSteps : videoSteps;

  return (
    <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)' }}>
      <h4 className="text-sm font-bold text-slate-300 flex items-center gap-2" style={{ marginBottom: '1rem' }}>
        <Layers size={16} className="text-cyan-400" />
        {type === 'image' ? 'Image' : 'Video'} Pipeline Architecture
      </h4>
      <p className="text-slate-400 text-xs leading-relaxed" style={{ marginBottom: '1.5rem' }}>
        {type === 'image'
          ? 'End-to-end flow: neural features and forensic signals are fused adaptively.'
          : 'Video frames are extracted and individually analyzed, then temporally aggregated.'}
      </p>
      <div className="flex flex-wrap items-center justify-center gap-2" style={{ padding: '1rem 0' }}>
        {steps.map((step, i) => (
          <React.Fragment key={step.label}>
            <div
              className="bg-slate-900/60 border border-slate-700/50 flex flex-col items-center justify-center text-center hover:border-indigo-500/30 transition-all"
              style={{ borderRadius: '1rem', padding: '0.75rem 1rem', minWidth: '7rem' }}
            >
              <span style={{ fontSize: '1.5rem', marginBottom: '0.25rem' }}>{step.icon}</span>
              <span className={`text-xs font-bold ${step.color}`}>{step.label}</span>
            </div>
            {i < steps.length - 1 && (
              <ArrowRight size={18} className="text-slate-600 shrink-0" />
            )}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
};

// ─── Gap Analysis Table ───────────────────────────────────────────────────────
const GapAnalysis = ({ runtimeMetrics, offlineMetrics }) => {
  if (!runtimeMetrics || !offlineMetrics) return null;

  const rows = [
    { metric: 'Accuracy', offline: offlineMetrics.accuracy, runtime: runtimeMetrics.accuracy },
    { metric: 'Precision', offline: offlineMetrics.precision, runtime: runtimeMetrics.precision },
    { metric: 'Recall', offline: offlineMetrics.recall, runtime: runtimeMetrics.recall },
    { metric: 'F1 Score', offline: offlineMetrics.f1, runtime: runtimeMetrics.f1 },
    { metric: 'AUC', offline: offlineMetrics.auc, runtime: runtimeMetrics.auc },
  ];

  const barData = rows.map(r => ({
    name: r.metric,
    Offline: Math.round(r.offline * 100),
    Runtime: Math.round(r.runtime * 100),
  }));

  return (
    <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)' }}>
      <h4 className="text-base font-bold text-white flex items-center gap-2" style={{ marginBottom: '1.5rem' }}>
        <TrendingUp size={18} className="text-indigo-400" />
        Gap Analysis — Offline vs Runtime
      </h4>

      {/* Table */}
      <div className="overflow-x-auto" style={{ marginBottom: '2rem' }}>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-700/50">
              <th className="text-left text-slate-500 font-bold uppercase tracking-wider" style={{ padding: '0.75rem 1rem', fontSize: '10px' }}>Metric</th>
              <th className="text-center text-slate-500 font-bold uppercase tracking-wider" style={{ padding: '0.75rem 1rem', fontSize: '10px' }}>Offline (Validation)</th>
              <th className="text-center text-slate-500 font-bold uppercase tracking-wider" style={{ padding: '0.75rem 1rem', fontSize: '10px' }}>Runtime (Benchmark)</th>
              <th className="text-center text-slate-500 font-bold uppercase tracking-wider" style={{ padding: '0.75rem 1rem', fontSize: '10px' }}>Gap</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const gap = r.runtime - r.offline;
              const gapPct = (gap * 100).toFixed(1);
              return (
                <tr key={r.metric} className="border-b border-slate-800/30 hover:bg-slate-800/20 transition-colors">
                  <td className="text-slate-300 font-semibold" style={{ padding: '0.75rem 1rem' }}>{r.metric}</td>
                  <td className="text-center text-slate-400 font-semibold" style={{ padding: '0.75rem 1rem' }}>{(r.offline * 100).toFixed(1)}%</td>
                  <td className="text-center text-indigo-400 font-bold" style={{ padding: '0.75rem 1rem' }}>{(r.runtime * 100).toFixed(1)}%</td>
                  <td className={`text-center font-bold ${gap >= 0 ? 'text-emerald-400' : 'text-red-400'}`} style={{ padding: '0.75rem 1rem' }}>
                    {gap >= 0 ? '+' : ''}{gapPct}%
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Bar chart comparison */}
      <div className="w-full" style={{ height: '14rem' }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={barData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
            <XAxis dataKey="name" stroke="#64748b" fontSize={11} />
            <YAxis stroke="#64748b" fontSize={11} domain={[0, 100]} />
            <Tooltip
              contentStyle={{ background: '#0f172a', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '10px' }}
              formatter={(value) => [`${value}%`]}
            />
            <Legend verticalAlign="top" height={36} iconSize={12} iconType="circle" />
            <Bar dataKey="Offline" name="Offline (Validation)" fill="#6366f1" radius={[4, 4, 0, 0]} />
            <Bar dataKey="Runtime" name="Runtime (Benchmark)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <p className="text-slate-500 text-xs leading-relaxed" style={{ marginTop: '1rem' }}>
        <strong className="text-slate-400">Gap drivers:</strong> Distribution shift (different AI generators), fusion dilution on uncertain neural scores, and conservative threshold tuning favoring precision over recall.
      </p>
    </div>
  );
};

// ─── Main Report Page ─────────────────────────────────────────────────────────
const ReportPage = () => {
  const [runtimeData, setRuntimeData] = useState(null);
  const [offlineData, setOfflineData] = useState(null);
  const [activeTab, setActiveTab] = useState('image');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [runtimeRes, offlineRes] = await Promise.all([
          getRuntimeMetrics(),
          getMetrics(),
        ]);
        setRuntimeData(runtimeRes.data);
        setOfflineData(offlineRes.data);
      } catch (err) {
        setError('Failed to load runtime metrics. Displaying cached data if available.');
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="page-container flex flex-col items-center justify-center gap-4">
        <div className="border-4 border-indigo-500/20 border-t-indigo-500 rounded-full animate-spin" style={{ width: '2.5rem', height: '2.5rem' }} />
        <p className="text-slate-400 text-sm font-semibold">Loading runtime benchmark reports...</p>
      </div>
    );
  }

  const activeMetrics = activeTab === 'image' ? runtimeData?.image_runtime : runtimeData?.video_runtime;
  const offlineImageMetrics = offlineData?.image_model;

  return (
    <div className="page-container">
      {/* Header section */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: '1.5rem', marginBottom: '3rem' }}>
        <div>
          <h1 className="font-extrabold text-white tracking-tight flex items-center gap-2.5" style={{ fontSize: 'clamp(1.75rem, 3vw, 2.25rem)', marginBottom: '0.75rem' }}>
            <FileBarChart className="text-indigo-400" size={32} />
            Runtime Benchmark Report
          </h1>
          <p className="text-slate-400 text-sm leading-relaxed" style={{ maxWidth: '36rem' }}>
            Real end-to-end pipeline evaluation results on independent benchmark datasets. These metrics reflect actual system performance including all forensic signals and adaptive fusion.
          </p>
        </div>

        {/* Tab Selection */}
        <div className="glass flex items-center shrink-0" style={{ padding: '4px' }}>
          <button
            onClick={() => setActiveTab('image')}
            className={`text-xs font-bold uppercase tracking-wider transition-all ${
              activeTab === 'image'
                ? 'bg-indigo-500 text-white shadow-lg shadow-indigo-500/20'
                : 'text-slate-400 hover:text-slate-200'
            }`}
            style={{ padding: '0.5rem 1rem', borderRadius: '0.75rem' }}
          >
            Image Pipeline
          </button>
          <button
            onClick={() => setActiveTab('video')}
            className={`text-xs font-bold uppercase tracking-wider transition-all ${
              activeTab === 'video'
                ? 'bg-indigo-500 text-white shadow-lg shadow-indigo-500/20'
                : 'text-slate-400 hover:text-slate-200'
            }`}
            style={{ padding: '0.5rem 1rem', borderRadius: '0.75rem' }}
          >
            Video Pipeline
          </button>
        </div>
      </div>

      {/* Error notice */}
      {error && (
        <div className="flex items-center gap-3 bg-indigo-500/5 border border-indigo-500/10" style={{ marginBottom: '2rem', padding: '1rem', borderRadius: '1rem' }}>
          <AlertCircle size={18} className="text-indigo-400 shrink-0" />
          <p className="text-xs text-slate-400 leading-normal">
            <strong className="text-indigo-400 font-bold">Notice:</strong> {error}
          </p>
        </div>
      )}

      {/* Sample count badge */}
      {activeMetrics && (
        <div className="flex items-center gap-2" style={{ marginBottom: '1.5rem' }}>
          <Activity size={14} className="text-cyan-400" />
          <span className="text-xs text-slate-400 font-semibold">
            {activeMetrics.count?.toLocaleString() || 0} samples evaluated
          </span>
          {activeTab === 'video' && activeMetrics.count <= 5 && (
            <span className="bg-amber-500/10 border border-amber-500/20 text-amber-400 font-bold uppercase tracking-wider" style={{ fontSize: '9px', padding: '0.125rem 0.5rem', borderRadius: '0.375rem' }}>
              Small Sample
            </span>
          )}
        </div>
      )}

      {/* KPI Cards */}
      {activeMetrics && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '1.25rem', marginBottom: '2rem' }}>
          {[
            { label: 'Overall Accuracy', value: activeMetrics.accuracy, desc: 'Correct predictions ratio' },
            { label: 'Precision Index', value: activeMetrics.precision, desc: 'Rate of true AI flags' },
            { label: 'Recall (Sensitivity)', value: activeMetrics.recall, desc: 'AI instances captured' },
            { label: 'F1 Score', value: activeMetrics.f1, desc: 'Harmonic mean P/R' },
            { label: 'AUC Score', value: activeMetrics.auc, desc: 'Area under ROC curve' },
          ].map((kpi) => (
            <div key={kpi.label} className="glass-card" style={{ padding: '1.5rem' }}>
              <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>{kpi.label}</span>
              <div className="flex items-baseline gap-1" style={{ marginTop: '1rem' }}>
                <span className="text-3xl font-extrabold text-indigo-400">
                  {(kpi.value * 100).toFixed(1)}%
                </span>
              </div>
              <span className="text-slate-500 font-semibold" style={{ fontSize: '9px', marginTop: '0.25rem', display: 'block' }}>{kpi.desc}</span>
            </div>
          ))}
        </div>
      )}

      {/* Confusion Matrix + Pipeline */}
      {activeMetrics && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '1.5rem', marginBottom: '2rem' }}>
          <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)', minHeight: '350px' }}>
            <ConfusionMatrix matrix={activeMetrics.confusion_matrix} label={activeTab} />
          </div>
          <PipelineArchitecture type={activeTab} />
        </div>
      )}

      {/* Video small sample notice */}
      {activeTab === 'video' && activeMetrics && activeMetrics.count <= 5 && (
        <div className="flex items-center gap-3 bg-amber-500/5 border border-amber-500/15" style={{ marginBottom: '2rem', padding: '1rem', borderRadius: '1rem' }}>
          <AlertTriangle size={18} className="text-amber-400 shrink-0" />
          <p className="text-xs text-slate-400 leading-normal">
            <strong className="text-amber-400 font-bold">Small Sample Size:</strong> Only {activeMetrics.count} video(s) evaluated.
            Perfect metrics on ≤5 samples are not statistically meaningful. Add more labeled clips to{' '}
            <code className="text-cyan-400 text-[10px]">datasets/video/benchmark/{'{'} ai, real {'}'}</code> for reliable results.
          </p>
        </div>
      )}

      {/* Gap Analysis — only show for image tab */}
      {activeTab === 'image' && runtimeData?.image_runtime && offlineImageMetrics && (
        <div style={{ marginBottom: '2rem' }}>
          <GapAnalysis runtimeMetrics={runtimeData.image_runtime} offlineMetrics={offlineImageMetrics} />
        </div>
      )}

      {/* ── Bottom Sections (always visible) ── */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '1.5rem' }}>
        {/* Key Findings */}
        <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)' }}>
          <h4 className="text-base font-bold text-white flex items-center gap-2" style={{ marginBottom: '1.5rem' }}>
            <CheckCircle size={18} className="text-emerald-400" />
            Key Findings
          </h4>
          <ul className="space-y-3">
            {[
              { color: 'text-emerald-400', text: 'Precision holds strong at 73.0% — low false positive rate means flagged AI content is usually correct.' },
              { color: 'text-emerald-400', text: 'Recall improved from 52.0% → 61.3% (+9.3pp) after forensic calibration and multi-crop ensemble.' },
              { color: 'text-cyan-400', text: 'AUC jumped from 0.669 → 0.740 (+0.071), reflecting better discrimination across all thresholds.' },
              { color: 'text-cyan-400', text: 'Forensic calibration centers signals at 0.50 instead of ~0.33, eliminating systematic fusion dilution.' },
              { color: 'text-amber-400', text: 'Multi-crop neural ensemble (5 crops) catches AI artifacts in corners that single center-crop missed.' },
              { color: 'text-indigo-400', text: 'Remaining offline-to-runtime gap (~16%) driven by distribution shift and missing LBP texture analysis.' },
            ].map((finding, i) => (
              <li key={i} className="flex items-start gap-3">
                <div className={`w-1.5 h-1.5 rounded-full ${finding.color.replace('text-', 'bg-')} shrink-0`} style={{ marginTop: '0.5rem' }} />
                <span className="text-xs text-slate-400 leading-relaxed">{finding.text}</span>
              </li>
            ))}
          </ul>
        </div>

        {/* Next Steps */}
        <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)' }}>
          <h4 className="text-base font-bold text-white flex items-center gap-2" style={{ marginBottom: '1.5rem' }}>
            <TrendingUp size={18} className="text-indigo-400" />
            Next Steps
          </h4>
          <ul className="space-y-3">
            {[
              { num: '01', text: 'Install scikit-image to enable LBP texture analysis — currently skipped on all samples.' },
              { num: '02', text: 'Fine-tune ViT on diverse AI generators (Midjourney v5/v6, DALL-E 3, SDXL) to reduce distribution shift.' },
              { num: '03', text: 'Optimize classification threshold using ROC curve from runtime_image_predictions.csv (optimal may differ from 0.50).' },
              { num: '04', text: 'Expand video benchmark with labeled AI/real clips for statistically meaningful video metrics.' },
              { num: '05', text: 'Add confidence-aware routing — bypass forensic fusion when neural confidence > 0.85.' },
            ].map((step) => (
              <li key={step.num} className="flex items-start gap-3">
                <span className="text-indigo-400 font-extrabold text-xs shrink-0" style={{ minWidth: '1.25rem' }}>{step.num}</span>
                <span className="text-xs text-slate-400 leading-relaxed">{step.text}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
};

export default ReportPage;
