// Stage plan and progress math for the in-browser synthesis.
// Weights are rough seconds on a fast desktop; they only shape the bar, they are not promises.
export type StageId = 'locate' | 'download' | 'boot' | 'graphs' | 'vote' | 'force' | 'relax' | 'finish' | 'save';

export const STAGES: Record<StageId, { label: string; weight: number }> = {
  locate: { label: 'Finding nearby tags', weight: 1 },
  download: { label: 'Downloading the rendering engine', weight: 12 },
  boot: { label: 'Starting the engine', weight: 6 },
  graphs: { label: 'Tracing tag outlines', weight: 8 },
  vote: { label: 'Choosing shapes to combine', weight: 1 },
  force: { label: 'Measuring local influence', weight: 4 },
  relax: { label: 'Shaping the mark', weight: 2.5 },
  finish: { label: 'Cleaning up strokes', weight: 4.5 },
  save: { label: 'Saving to the shared cache', weight: 0.5 },
};

export function planStages(opts: { coldEngine: boolean; engineRunning: boolean }): StageId[] {
  const plan: StageId[] = ['locate'];
  if (opts.coldEngine && !opts.engineRunning) plan.push('download');
  if (!opts.engineRunning) plan.push('boot');
  return [...plan, 'graphs', 'vote', 'force', 'relax', 'finish', 'save'];
}

export const totalWeight = (plan: StageId[]) => plan.reduce((sum, id) => sum + STAGES[id].weight, 0);

/** Overall completion in 0..1 for the current stage and its own 0..1 fraction. */
export function overallProgress(plan: StageId[], current: StageId, fraction: number): number {
  const index = plan.indexOf(current);
  if (index < 0) return 0;
  const before = plan.slice(0, index).reduce((sum, id) => sum + STAGES[id].weight, 0);
  return Math.min(1, (before + STAGES[current].weight * Math.min(1, Math.max(0, fraction))) / totalWeight(plan));
}

/** Seconds left, from the pace measured since compute began (or a device-speed guess early on). */
export function secondsRemaining(plan: StageId[], current: StageId, fraction: number,
                                 computeElapsedS: number, speedFactor: number): number | null {
  if (!plan.includes(current) || current === 'locate' || current === 'download') return null;
  const computePlan = plan.filter((id) => id !== 'locate' && id !== 'download');
  const total = totalWeight(computePlan);
  const done = computePlan.slice(0, computePlan.indexOf(current)).reduce((sum, id) => sum + STAGES[id].weight, 0)
    + STAGES[current].weight * fraction;
  const pace = done >= 3 ? computeElapsedS / done : speedFactor;
  return Math.max(0, (total - done) * pace);
}

export const formatSeconds = (s: number) => (s < 5 ? 'a few seconds' : `${Math.round(s / 5) * 5} s`);
export const mib = (bytes: number) => (bytes / 1048576).toFixed(bytes < 10485760 ? 1 : 0);
