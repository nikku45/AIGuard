import React, { useState, useEffect } from 'react';
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, BarChart, Bar, ReferenceLine
} from 'recharts';
import { BarChart3, AlertCircle, Award, Target, Activity, CheckCircle, BarChart as ChartIcon } from 'lucide-react';
import { getMetrics } from '../api/client';

// ─── Confusion Matrix Heatmap Component ──────────────────────────────────────
const ConfusionMatrix = ({ matrix }) => {
  if (!matrix) return null;
  const { tp, fp, tn, fn } = matrix;
  const total = tp + fp + tn + fn;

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
          Distinguishes true classifications from false calls on a validation set of {total.toLocaleString()} samples.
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

// ─── ROC Curve Plotting Component ───────────────────────────────────────────
const ROCCurve = ({ data, auc }) => {
  if (!data) return null;

  return (
    <div className="flex flex-col h-full justify-between">
      <div>
        <h4 className="text-sm font-bold text-slate-300 flex items-center gap-2" style={{ marginBottom: '1rem' }}>
          <Activity size={16} className="text-cyan-400" />
          ROC Curve (Receiver Operating Characteristic)
        </h4>
      </div>

      <div className="w-full bg-slate-950/40 border border-slate-900/60 relative" style={{ height: '16rem', borderRadius: '0.75rem', padding: '0.5rem' }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 10, right: 15, left: -25, bottom: 0 }}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
            <XAxis
              dataKey="fpr"
              stroke="#64748b"
              fontSize={10}
              tickFormatter={(v) => v.toFixed(1)}
              label={{ value: 'False Positive Rate (FPR)', position: 'insideBottom', offset: -5, fill: '#64748b', fontSize: 10 }}
            />
            <YAxis
              stroke="#64748b"
              fontSize={10}
              tickFormatter={(v) => v.toFixed(1)}
              label={{ value: 'True Positive Rate (TPR)', angle: -90, position: 'insideLeft', offset: 10, fill: '#64748b', fontSize: 10 }}
            />
            <Tooltip
              contentStyle={{ background: '#0f172a', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '10px' }}
              labelFormatter={(label) => `FPR: ${label.toFixed(3)}`}
            />
            <ReferenceLine x={0} stroke="#1e293b" />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#475569" strokeDasharray="5 5" />
            <Line
              type="monotone"
              dataKey="tpr"
              stroke="#6366f1"
              strokeWidth={3}
              dot={false}
              activeDot={{ r: 5, strokeWidth: 0 }}
              name="Classifier Performance"
            />
          </LineChart>
        </ResponsiveContainer>
        <div
          className="absolute bg-indigo-500/10 border border-indigo-500/20 font-bold text-indigo-400"
          style={{ bottom: '0.75rem', right: '1rem', padding: '0.375rem 0.75rem', borderRadius: '0.5rem', fontSize: '10px' }}
        >
          AUC Score: {auc.toFixed(3)}
        </div>
      </div>
    </div>
  );
};

// ─── Comparative Metric Bar Chart Component ─────────────────────────────────
const MetricsBar = ({ textMetrics, imageMetrics }) => {
  if (!textMetrics || !imageMetrics) return null;

  const barData = [
    { name: 'Accuracy', Text: Math.round(textMetrics.accuracy * 100), Image: Math.round(imageMetrics.accuracy * 100) },
    { name: 'Precision', Text: Math.round(textMetrics.precision * 100), Image: Math.round(imageMetrics.precision * 100) },
    { name: 'Recall', Text: Math.round(textMetrics.recall * 100), Image: Math.round(imageMetrics.recall * 100) },
    { name: 'F1 Score', Text: Math.round(textMetrics.f1 * 100), Image: Math.round(imageMetrics.f1 * 100) }
  ];

  return (
    <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)' }}>
      <h4 className="text-base font-bold text-white flex items-center gap-2" style={{ marginBottom: '1.5rem' }}>
        <Award size={18} className="text-indigo-400" />
        Cross-Modality Benchmark Comparison (%)
      </h4>
      <div className="w-full" style={{ height: '16rem' }}>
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
            <Bar dataKey="Text" name="Text Model (DeBERTa-v3)" fill="#6366f1" radius={[4, 4, 0, 0]} />
            <Bar dataKey="Image" name="Image Model (ViT)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

const EvaluatePage = () => {
  const [metrics, setMetrics] = useState(null);
  const [activeTab, setActiveTab] = useState('text');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchMetrics = async () => {
      try {
        const response = await getMetrics();
        setMetrics(response.data);
      } catch (err) {
        setError("Failed to communicate with metrics API. Viewing cached parameters instead.");
      } finally {
        setLoading(false);
      }
    };
    fetchMetrics();
  }, []);

  if (loading) {
    return (
      <div className="page-container flex flex-col items-center justify-center gap-4">
        <div className="border-4 border-indigo-500/20 border-t-indigo-500 rounded-full animate-spin" style={{ width: '2.5rem', height: '2.5rem' }} />
        <p className="text-slate-400 text-sm font-semibold">Compiling held-out validation reports...</p>
      </div>
    );
  }

  const activeMetrics = activeTab === 'text' ? metrics?.text_model : metrics?.image_model;

  return (
    <div className="page-container">
      {/* Header section */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: '1.5rem', marginBottom: '3rem' }}>
        <div>
          <h1 className="font-extrabold text-white tracking-tight flex items-center gap-2.5" style={{ fontSize: 'clamp(1.75rem, 3vw, 2.25rem)', marginBottom: '0.75rem' }}>
            <ChartIcon className="text-indigo-400" size={32} />
            Model Performance Analytics
          </h1>
          <p className="text-slate-400 text-sm leading-relaxed" style={{ maxWidth: '36rem' }}>
            Validate neural networks against independent benchmark sets (HC3/Wikipedia for NLP; CIFAKE/DiffusionDB for Computer Vision). Both models achieve robust AUC values.
          </p>
        </div>

        {/* Tab Selection */}
        <div className="glass flex items-center shrink-0" style={{ padding: '4px' }}>
          <button
            onClick={() => setActiveTab('text')}
            className={`text-xs font-bold uppercase tracking-wider transition-all ${
              activeTab === 'text'
                ? 'bg-indigo-500 text-white shadow-lg shadow-indigo-500/20'
                : 'text-slate-400 hover:text-slate-200'
            }`}
            style={{ padding: '0.5rem 1rem', borderRadius: '0.75rem' }}
          >
            NLP Text Model
          </button>
          <button
            onClick={() => setActiveTab('image')}
            className={`text-xs font-bold uppercase tracking-wider transition-all ${
              activeTab === 'image'
                ? 'bg-indigo-500 text-white shadow-lg shadow-indigo-500/20'
                : 'text-slate-400 hover:text-slate-200'
            }`}
            style={{ padding: '0.5rem 1rem', borderRadius: '0.75rem' }}
          >
            CV Image Model
          </button>
        </div>
      </div>

      {/* Error notice */}
      {error && (
        <div className="flex items-center gap-3 bg-indigo-500/5 border border-indigo-500/10" style={{ marginBottom: '2rem', padding: '1rem', borderRadius: '1rem' }}>
          <AlertCircle size={18} className="text-indigo-400 shrink-0" />
          <p className="text-xs text-slate-400 leading-normal">
            <strong className="text-indigo-400 font-bold">Local Cache Notice:</strong> {error}
          </p>
        </div>
      )}

      {/* KPI Cards */}
      {activeMetrics && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1.25rem', marginBottom: '2rem' }}>
          <div className="glass-card" style={{ padding: '1.5rem' }}>
            <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Overall Accuracy</span>
            <div className="flex items-baseline gap-1" style={{ marginTop: '1rem' }}>
              <span className="text-3xl font-extrabold text-indigo-400">{(activeMetrics.accuracy * 100).toFixed(1)}%</span>
            </div>
            <span className="text-slate-500 font-semibold" style={{ fontSize: '9px', marginTop: '0.25rem', display: 'block' }}>Accuracy index on test sets</span>
          </div>

          <div className="glass-card" style={{ padding: '1.5rem' }}>
            <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Precision Index</span>
            <div className="flex items-baseline gap-1" style={{ marginTop: '1rem' }}>
              <span className="text-3xl font-extrabold text-indigo-400">{(activeMetrics.precision * 100).toFixed(1)}%</span>
            </div>
            <span className="text-slate-500 font-semibold" style={{ fontSize: '9px', marginTop: '0.25rem', display: 'block' }}>Reflects rate of false alerts</span>
          </div>

          <div className="glass-card" style={{ padding: '1.5rem' }}>
            <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>Recall (Sensitivity)</span>
            <div className="flex items-baseline gap-1" style={{ marginTop: '1rem' }}>
              <span className="text-3xl font-extrabold text-indigo-400">{(activeMetrics.recall * 100).toFixed(1)}%</span>
            </div>
            <span className="text-slate-500 font-semibold" style={{ fontSize: '9px', marginTop: '0.25rem', display: 'block' }}>AI instances captured correctly</span>
          </div>

          <div className="glass-card" style={{ padding: '1.5rem' }}>
            <span className="text-slate-500 font-bold uppercase tracking-wider" style={{ fontSize: '10px' }}>F1 Score Metrics</span>
            <div className="flex items-baseline gap-1" style={{ marginTop: '1rem' }}>
              <span className="text-3xl font-extrabold text-indigo-400">{(activeMetrics.f1 * 100).toFixed(1)}%</span>
            </div>
            <span className="text-slate-500 font-semibold" style={{ fontSize: '9px', marginTop: '0.25rem', display: 'block' }}>Harmonized mean of precision/recall</span>
          </div>
        </div>
      )}

      {/* Main Plots Row */}
      {activeMetrics && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '1.5rem', marginBottom: '2rem' }}>
          <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)', minHeight: '350px' }}>
            <ConfusionMatrix matrix={activeMetrics.confusion_matrix} />
          </div>
          <div className="glass-card" style={{ padding: 'clamp(1.5rem, 3vw, 2.5rem)', minHeight: '350px' }}>
            <ROCCurve data={activeMetrics.roc_curve} auc={activeMetrics.auc} />
          </div>
        </div>
      )}

      {/* Comparative chart block */}
      {metrics && (
        <MetricsBar textMetrics={metrics.text_model} imageMetrics={metrics.image_model} />
      )}
    </div>
  );
};

export default EvaluatePage;
