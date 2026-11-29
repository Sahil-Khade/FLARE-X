import React from 'react';
import { 
  ShieldCheck, 
  Cpu, 
  Database, 
  Layers, 
  Lock, 
  CheckCircle2, 
  AlertCircle 
} from 'lucide-react';

export const AboutPage: React.FC = () => {
  return (
    <div style={{ maxWidth: '1440px', margin: '0 auto', padding: '1.5rem 2rem', display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Title */}
      <div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
          <ShieldCheck size={24} color="var(--cyan-bright)" />
          <h2 style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: '1.5rem', color: '#ffffff' }}>
            System Architecture &amp; How It Works
          </h2>
        </div>
        <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
          Plain-language summary of how the four modules fit together, how the defense detects attacks, and what the image guardrails actually do.
        </p>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: '1.5rem' }}>
        {/* Module Separation Card */}
        <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--cyan-bright)' }}>
            <Layers size={20} />
            <h3 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '1.1rem' }}>
              Code Module Separation
            </h3>
          </div>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            Four modules with no cross-imports, so a bug or change in one cannot silently break another:
          </p>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', fontSize: '0.8rem' }}>
            <div style={{ padding: '0.75rem', background: 'var(--bg-secondary)', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
              <strong style={{ color: '#67e8f9' }}>1. fl/ â€” Federated Learning</strong>
              <p style={{ color: 'var(--text-muted)', marginTop: '0.2rem' }}>
                Trains the pneumonia model locally on each hospital's data and averages the weight updates (FedAvg). It knows nothing about detection or the audit log.
              </p>
            </div>

            <div style={{ padding: '0.75rem', background: 'var(--bg-secondary)', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
              <strong style={{ color: '#34d399' }}>2. detection/ â€” Poisoning Defense</strong>
              <p style={{ color: 'var(--text-muted)', marginTop: '0.2rem' }}>
                Inspects only anonymous parameter deltas via head-weighted blended cosine thresholding (active gate) with MAD robust Z-scores recorded as diagnostic telemetry. No image data, no ground-truth labels, no blockchain.
              </p>
            </div>

            <div style={{ padding: '0.75rem', background: 'var(--bg-secondary)', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
              <strong style={{ color: '#c084fc' }}>3. blockchain/ â€” Audit Log</strong>
              <p style={{ color: 'var(--text-muted)', marginTop: '0.2rem' }}>
                Records a SHA-256 hash of each round's verdict so that any after-the-fact edits are detectable. It never influences which updates are included.
              </p>
            </div>

            <div style={{ padding: '0.75rem', background: 'var(--bg-secondary)', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
              <strong style={{ color: '#fbbf24' }}>4. orchestrator.py â€” Coordinator</strong>
              <p style={{ color: 'var(--text-muted)', marginTop: '0.2rem' }}>
                The only file that imports all three modules. It runs the training loop and streams live updates to the browser over WebSocket.
              </p>
            </div>
          </div>
        </div>

        {/* Statistical Defense Card */}
        <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#10b981' }}>
            <Cpu size={20} />
            <h3 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '1.1rem' }}>
              Blended-Cosine Defense &amp; MAD Telemetry
            </h3>
          </div>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            Detects label-flip and sign-flip updates via head-weighted blended cosine thresholding, 2-strike permanent quarantine, and MAD-scaled Z-score telemetry:
          </p>

          <div style={{ background: 'rgba(11, 18, 32, 0.9)', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-subtle)', fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: '#e2e8f0', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>// 1. Coordinate-wise Median Reference:</span>
              <div style={{ color: '#67e8f9' }}>V_med = median(Delta_1, ..., Delta_N)</div>
            </div>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>// 2. Active Rejection Gate (Blended Cosine):</span>
              <div style={{ color: '#67e8f9' }}>S_blended = 0.70*cos_head + 0.30*cos_full</div>
              <div style={{ color: '#67e8f9' }}>Reject iff S_blended &lt; -0.10 (R1-2) or &lt; 0.00 (R3+)</div>
            </div>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>// 3. Statistical Telemetry Only (Non-Gating):</span>
              <div style={{ color: '#94a3b8' }}>MAD = median(|S_i - median(S)|); Robust_Z logged for UI/audit</div>
            </div>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>// 4. 2-Strike Permanent Quarantine:</span>
              <div style={{ color: '#34d399' }}>Trust 100 (-30 reject, +10 accept); Exclude iff Trust &lt; 50 or K=2 of M=3 (no reinstatement)</div>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'flex-start', gap: '0.5rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            <CheckCircle2 size={16} color="#10b981" style={{ flexShrink: 0, marginTop: '2px' }} />
            <span>
              <strong>Warm-up Thresholding (Rounds 1–2):</strong> Early rounds use a stricter negative cosine cutoff (&lt; -0.10 vs &lt; 0.00 later) before 2-strike permanent quarantine can lock in on round 2+.
            </span>
          </div>
        </div>

        {/* Image Guardrails Card */}
        <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#f59e0b' }}>
            <Lock size={20} />
            <h3 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '1.1rem' }}>
              Image Guardrails (Hard Reject + Soft Warning)
            </h3>
          </div>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            Before any image reaches the model, fast checks reject files that are clearly not chest X-rays. There are two tiers:
          </p>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', fontSize: '0.8rem' }}>
            <div style={{ padding: '0.75rem', background: 'rgba(239,68,68,0.08)', borderRadius: '8px', border: '1px solid rgba(239,68,68,0.3)' }}>
              <strong style={{ color: '#f87171' }}>Hard Reject — image blocked, no result shown</strong>
              <ul style={{ color: 'var(--text-muted)', marginTop: '0.4rem', paddingLeft: '1.1rem', lineHeight: '1.7' }}>
                <li>File cannot be decoded as an image</li>
                <li>Either side is under 32 px (too small to analyse)</li>
                <li>Aspect ratio wider than 2.5 : 1 or taller than 1 : 0.4 (not X-ray shaped)</li>
                <li>Blank or flat — pixel standard deviation below 8 / 255</li>
                <li>Strongly coloured — mean RGB channel difference above 20 / 255 (not grayscale)</li>
              </ul>
            </div>

            <div style={{ padding: '0.75rem', background: 'rgba(251,191,36,0.08)', borderRadius: '8px', border: '1px solid rgba(251,191,36,0.3)' }}>
              <strong style={{ color: '#fbbf24' }}>Soft Warning — result still shown, flagged as uncertain</strong>
              <p style={{ color: 'var(--text-muted)', marginTop: '0.2rem' }}>
                If the model confidence is below 70 %, the prediction is returned but marked uncertain so the user knows to treat it with extra caution.
              </p>
            </div>
          </div>
        </div>

        {/* Audit Log Card */}
        <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#c084fc' }}>
            <Database size={20} />
            <h3 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '1.1rem' }}>
              Dual Blockchain &amp; Hash-Chain Audit Log
            </h3>
          </div>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            Every round's outcome is written to an append-only log so that any later edits are detectable:
          </p>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', fontSize: '0.8rem' }}>
            <div style={{ padding: '0.75rem', background: 'var(--bg-secondary)', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
              <strong style={{ color: '#c084fc' }}>Local Ganache EVM Smart Contract:</strong>
              <p style={{ color: 'var(--text-muted)', marginTop: '0.2rem' }}>
                When a local Ganache development node is running (port 8545), record fingerprints are written to AuditLog.sol on-chain via JSON-RPC.
              </p>
            </div>

            <div style={{ padding: '0.75rem', background: 'var(--bg-secondary)', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
              <strong style={{ color: '#67e8f9' }}>Simulated Local SHA-256 Hash-Chain (Fallback):</strong>
              <p style={{ color: 'var(--text-muted)', marginTop: '0.2rem' }}>
                When Ganache is unavailable, a locally persisted SHA-256 hash-chain ledger is saved to disk. This is a simulated tamper-evident audit log (not a decentralized Ethereum blockchain); any edit to local records mismatches the stored fingerprints on Verify.
              </p>
            </div>
          </div>
        </div>

        {/* Limitations Card */}
        <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem', gridColumn: '1 / -1' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#f59e0b' }}>
            <AlertCircle size={20} />
            <h3 style={{ fontFamily: 'var(--font-display)', fontWeight: 600, fontSize: '1.1rem' }}>
              Limitations
            </h3>
          </div>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            The model is trained on a small pediatric dataset (PneumoniaMNIST). It catches nearly all pneumonia cases but misses some normal X-rays â€” meaning it can over-diagnose. These are research / demo results, not clinical-grade performance.
          </p>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1.5rem', background: 'var(--bg-secondary)', padding: '0.75rem 1rem', borderRadius: '8px', border: '1px solid var(--border-subtle)', fontSize: '0.8rem' }}>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>Dataset: </span>
              <strong style={{ color: '#ffffff' }}>MedMNIST PneumoniaMNIST (Pediatric Cohort)</strong>
            </div>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>Specificity (Normal correctly identified): </span>
              <strong style={{ color: '#f59e0b' }}>76.1% (178 / 234 Normal verified)</strong>
            </div>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>Sensitivity (Pneumonia caught): </span>
              <strong style={{ color: '#34d399' }}>97.4% (380 / 390 Pneumonia caught)</strong>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
