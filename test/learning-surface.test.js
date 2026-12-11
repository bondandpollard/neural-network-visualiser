const test = require('node:test');
const assert = require('node:assert/strict');
const nn = require('../js/neural-network-engine.js');
const surface = require('../js/learning-surface.js');

const mode = 'hidden-xor';
const parameters = nn.defaultParameters(mode);
const example = { input1: 1, input2: 0, target: 1 };
const trace = nn.trainExample(mode, parameters, example, 0.1);

const near = (a, b, eps = 1e-12) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

test('grid sampling covers the full input square with finite predictions', () => {
  const grid = surface.sampleGrid(mode, parameters, 5);
  assert.equal(grid.length, 5);
  assert.equal(grid[0].length, 5);
  near(grid[0][0].input1, 0);
  near(grid[0][0].input2, 0);
  near(grid[4][4].input1, 1);
  near(grid[4][4].input2, 1);
  for (const row of grid) for (const point of row) {
    assert.ok(point.prediction >= 0 && point.prediction <= 1);
    assert.ok(Number.isFinite(point.prediction));
  }
});

test('sampled corner predictions match direct forward passes', () => {
  const grid = surface.sampleGrid(mode, parameters, 3);
  const corners = [
    [0, 0, { input1: 0, input2: 0, target: 0 }],
    [0, 2, { input1: 1, input2: 0, target: 1 }],
    [2, 0, { input1: 0, input2: 1, target: 1 }],
    [2, 2, { input1: 1, input2: 1, target: 0 }]
  ];
  for (const [row, col, ex] of corners) {
    near(grid[row][col].prediction, nn.forwardPass(mode, parameters, ex).prediction);
  }
});

test('interpolatedGrid honours both endpoints and blends linearly', () => {
  const before = surface.interpolatedGrid(mode, trace.before, trace.after, 4, 0);
  const after = surface.interpolatedGrid(mode, trace.before, trace.after, 4, 1);
  const half = surface.interpolatedGrid(mode, trace.before, trace.after, 4, 0.5);
  near(before[1][2].prediction, nn.forwardPass(mode, trace.before, { input1: before[1][2].input1, input2: before[1][2].input2, target: 0 }).prediction);
  near(after[1][2].prediction, nn.forwardPass(mode, trace.after, { input1: after[1][2].input1, input2: after[1][2].input2, target: 0 }).prediction);
  near(half[1][2].prediction, (before[1][2].prediction + after[1][2].prediction) / 2);
});

test('buildSurface uses the trace to morph from pre-update to post-update values', () => {
  const frame = { mode, phase: 'update', trace, examples: nn.dataset(mode) };
  const a = surface.buildSurface(frame, 3, 0);
  const b = surface.buildSurface(frame, 3, 1);
  const mid = surface.buildSurface(frame, 3, 0.5);
  near(a.examples[0].prediction, nn.forwardPass(mode, trace.before, a.examples[0]).prediction);
  near(b.examples[0].prediction, nn.forwardPass(mode, trace.after, b.examples[0]).prediction);
  near(mid.examples[0].prediction, (a.examples[0].prediction + b.examples[0].prediction) / 2);
});

test('surface helpers do not mutate parameters or traces', () => {
  const before = JSON.stringify(trace.before);
  const after = JSON.stringify(trace.after);
  const snapshot = JSON.stringify(trace);
  surface.sampleGrid(mode, trace.before, 5);
  surface.interpolatedGrid(mode, trace.before, trace.after, 5, 0.3);
  surface.buildSurface({ mode, phase: 'update', trace, examples: nn.dataset(mode) }, 5, 0.8);
  assert.equal(JSON.stringify(trace.before), before);
  assert.equal(JSON.stringify(trace.after), after);
  assert.equal(JSON.stringify(trace), snapshot);
});

test('projection returns finite screen coordinates and positive scale', () => {
  const q = surface.project({ x: 0.4, y: 1.1, z: -0.6 }, { yaw: -0.5, pitch: -0.2, zoom: 1.2 }, 800, 420);
  assert.ok(Number.isFinite(q.x) && Number.isFinite(q.y) && Number.isFinite(q.z));
  assert.ok(q.scale > 0);
});
