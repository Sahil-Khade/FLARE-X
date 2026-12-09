import React from 'react';
import {
  ShieldCheck,
  Activity,
  Lock,
  Database,
  Sparkles,
  AlertCircle,
} from 'lucide-react';

export const AboutPage: React.FC = () => {
  return (
    <div style={{ maxWidth: '1120px', margin: '0 auto', padding: '1.5rem 2rem', display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Header */}
      <div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
          <ShieldCheck size={24} color="var(--cyan-bright)" />
          <h2 style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: '1.5rem', color: '#ffffff' }}>
            About FLARE-X
          </h2>
        </div>
        <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
          A privacy-preserving Federated Learning demo for healthcare security, auditability, and explainable chest X-ray prediction.
        </p>
      </div>

      {/* What it is & Why it was built */}
      <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--cyan-bright)' }}>
          <Activity size={20} />
          <h3 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '1.1rem' }}>
            What FLARE-X Is &amp; Why It Was Built
          </h3>
        </div>
        <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: '1.65' }}>
          Hospitals rarely share raw patient X-rays across institutions because of privacy laws.{' '}
          <strong style={{ color: '#ffffff' }}>Federated Learning</strong> solves this by training a model locally at each site and combining only weight updates on a central coordinator.
        </p>
        <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: '1.65' }}>
          However, standard federation blindly trusts every participant. If a compromised client submits corrupted updates (such as flipped training labels), the shared model can miss serious cases. FLARE-X was built to demonstrate how hospitals can collaborate safely: training across <strong style={{ color: '#ffffff' }}>8 simulated hospital clients</strong>, automatically blocking malicious updates, recording tamper-evident audit trails, and inspecting model predictions.
        </p>
      </div>

      {/* Main Capabilities Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '1rem' }}>
        <div className="glass-panel" style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#67e8f9' }}>
            <Activity size={18} />
            <h4 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '0.95rem' }}>
              Federated Simulation
            </h4>
          </div>
          <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            Runs 8 simulated hospital nodes sequentially on local non-IID partitions without sharing raw chest X-rays.
          </p>
        </div>

        <div className="glass-panel" style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#34d399' }}>
            <Lock size={18} />
            <h4 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '0.95rem' }}>
              Poisoning Defense
            </h4>
          </div>
          <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            Flags abnormal update directions against consensus and quarantines repeat attackers before they corrupt global training.
          </p>
        </div>

        <div className="glass-panel" style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#c084fc' }}>
            <Database size={18} />
            <h4 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '0.95rem' }}>
              Tamper-Evident Ledger
            </h4>
          </div>
          <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            Logs cryptographic fingerprints of every round&apos;s verdict to a local Ganache node or SHA-256 hash-chain fallback.
          </p>
        </div>

        <div className="glass-panel" style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#fbbf24' }}>
            <Sparkles size={18} />
            <h4 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '0.95rem' }}>
              X-Ray Prediction &amp; XAI
            </h4>
          </div>
          <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            Screens uploads for invalid or color inputs and overlays a Grad-CAM heatmap showing an approximate visual indication of regions that influenced the model.
          </p>
        </div>
      </div>

      {/* Prototype Scope & Limitations */}
      <div className="glass-panel" style={{ padding: '1.25rem 1.5rem', borderColor: 'rgba(245, 158, 11, 0.35)', display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#f59e0b' }}>
          <AlertCircle size={18} />
          <h3 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '1rem' }}>
            Educational &amp; Research Prototype Scope
          </h3>
        </div>
        <ul style={{ fontSize: '0.83rem', color: 'var(--text-secondary)', paddingLeft: '1.2rem', lineHeight: '1.65', display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
          <li>
            <strong style={{ color: '#ffffff' }}>Simulated Hospitals:</strong> All 8 hospital clients run locally on one machine rather than across real hospital networks.
          </li>
          <li>
            <strong style={{ color: '#ffffff' }}>Benchmark Dataset:</strong> Models train on the public pediatric <code>PneumoniaMNIST</code> dataset (128×128 images are upscaled from 28×28 source scans, which adds no new medical detail).
          </li>
          <li>
            <strong style={{ color: '#ffffff' }}>Not Clinically Validated:</strong> FLARE-X is an educational/research system only—neither the model scores nor Grad-CAM heatmaps provide clinical diagnosis or anatomical localization.
          </li>
        </ul>
      </div>
    </div>
  );
};
