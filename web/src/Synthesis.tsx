import { useEffect, useState } from 'react';
import { type Capability } from './synth/capability';
import { STAGES, type StageId, formatSeconds, mib, overallProgress, secondsRemaining } from './synth/stages';

export const ENGINE_DOWNLOAD_MB = 26;

export type RunState = {
  plan: StageId[];
  stage: StageId;
  fraction: number;
  startedAt: number;
  computeStartedAt: number | null;
};

function useNow(active: boolean, interval = 250) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => setNow(Date.now()), interval);
    return () => clearInterval(timer);
  }, [active, interval]);
  return now;
}

/** The source tags, laid out like contact-sheet frames. Frames are "read" in step with the tracing stage. */
export function Mosaic({ tiles, run }: { tiles: string[]; run: RunState }) {
  const columns = Math.ceil(Math.sqrt(tiles.length));
  const reading = run.stage === 'graphs';
  const passed = run.plan.indexOf(run.stage) > run.plan.indexOf('graphs');
  const read = passed ? tiles.length : reading ? Math.floor(run.fraction * tiles.length) : 0;
  return <div className={`mosaic ${passed ? 'settled' : ''}`} style={{ gridTemplateColumns: `repeat(${columns}, 1fr)` }} aria-hidden="true">
    {tiles.map((src, i) => <img key={i} className={i < read ? 'tile read' : i === read && reading ? 'tile active' : 'tile'} src={src} alt="" />)}
  </div>;
}

export function ProgressPanel({ run, speed, onCancel }: { run: RunState; speed: number; onCancel: () => void }) {
  const now = useNow(true);
  const elapsed = (now - run.startedAt) / 1000;
  const computeElapsed = run.computeStartedAt ? (now - run.computeStartedAt) / 1000 : 0;
  const percent = Math.round(overallProgress(run.plan, run.stage, run.fraction) * 100);
  const left = secondsRemaining(run.plan, run.stage, run.fraction, computeElapsed, speed);
  const { label } = STAGES[run.stage];
  const index = run.plan.indexOf(run.stage);
  const detail = run.stage === 'download' ? `${mib(run.fraction * ENGINE_DOWNLOAD_MB * 1048576)} of ${ENGINE_DOWNLOAD_MB} MB`
    : run.stage === 'relax' ? `${Math.round(run.fraction * 100)}%` : '';
  return <div className="progress" role="progressbar" aria-label="Building your mark" aria-valuemin={0} aria-valuemax={100}
              aria-valuenow={percent} aria-valuetext={`${label}, ${percent} percent`}>
    <div className="segments" aria-hidden="true">
      {run.plan.map((id, i) => <i key={id} style={{ flexGrow: STAGES[id].weight }} className={i < index ? 'done' : i === index ? 'current' : ''}>
        <b style={{ transform: `scaleX(${i < index ? 1 : i === index ? run.fraction : 0})` }} />
      </i>)}
    </div>
    <div className="progress-line">
      <strong>{label}</strong>
      <span>{detail}</span>
      <span className="percent">{percent}%</span>
    </div>
    <div className="progress-meta">
      <span>{Math.floor(elapsed)} s elapsed{left !== null ? ` · about ${formatSeconds(left)} left` : ''}</span>
      <button type="button" className="link" onClick={onCancel}>Cancel</button>
    </div>
    <span className="sr-only" aria-live="polite">{label}</span>
  </div>;
}

/** Device verdict plus the data note. The only place that explains cost and limits. */
export function DeviceNote({ capability, engineWarm, onRetest }: { capability: Capability; engineWarm: boolean; onRetest: () => void }) {
  if (capability.state === 'limited') {
    return <div className="device limited" role="status">
      <strong>Cached results only on this device</strong>
      <p>{capability.reason} Your device is too limited to build new marks, so only results that are already in the shared cache are available. If your pin has none, you get the closest one.</p>
      <button type="button" className="link" onClick={onRetest}>Check again</button>
    </div>;
  }
  return <p className="data-note" role="note">
    {capability.state === 'checking' ? 'Checking whether this device can build new marks… ' : ''}
    {capability.state === 'capable' ? `New marks are built on your device, roughly ${formatSeconds(capability.estimatedSeconds)}. ` : ''}
    {engineWarm ? 'The rendering engine is already on this device. ' : `The first build downloads about ${ENGINE_DOWNLOAD_MB} MB, once. `}
    {capability.state === 'capable' && capability.slowConnection ? 'Your connection looks slow, so that may take a while. ' : ''}
    Cached results load instantly and use almost no data.
  </p>;
}
