(function (root) {
  'use strict';
  const engine = typeof require === 'function' && typeof module === 'object' && module.exports
    ? require('./neural-network-engine.js')
    : root.NeuralNetwork;

  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const mix = (a, b, t) => a + (b - a) * t;
  const fmt = value => value === null || value === undefined ? '—' : (Math.abs(value) >= 1e6 || (value !== 0 && Math.abs(value) < 0.000001) ? value.toExponential(5) : value.toFixed(6));

  function sampleGrid(mode, parameters, resolution) {
    const rows = [];
    for (let z = 0; z < resolution; z++) {
      const input2 = z / (resolution - 1);
      const row = [];
      for (let x = 0; x < resolution; x++) {
        const input1 = x / (resolution - 1);
        const prediction = engine.forwardPass(mode, parameters, { input1, input2, target: 0 }).prediction;
        row.push({ input1, input2, prediction });
      }
      rows.push(row);
    }
    return rows;
  }

  function examplePredictions(mode, parameters, examples) {
    return examples.map(example => ({
      input1: example.input1,
      input2: example.input2,
      target: example.target,
      prediction: engine.forwardPass(mode, parameters, example).prediction
    }));
  }

  function interpolatedGrid(mode, fromParameters, toParameters, resolution, t) {
    if (!fromParameters || !toParameters || t <= 0) return sampleGrid(mode, fromParameters || toParameters, resolution);
    if (t >= 1) return sampleGrid(mode, toParameters, resolution);
    const from = sampleGrid(mode, fromParameters, resolution);
    const to = sampleGrid(mode, toParameters, resolution);
    return from.map((row, z) => row.map((point, x) => ({
      input1: point.input1,
      input2: point.input2,
      prediction: mix(point.prediction, to[z][x].prediction, t)
    })));
  }

  function buildSurface(frame, resolution, t) {
    if (frame.trace && frame.phase === 'update') {
      return {
        grid: interpolatedGrid(frame.mode, frame.trace.before, frame.trace.after, resolution, t),
        examples: frame.examples ? frame.examples.map(example => ({
          ...example,
          prediction: mix(
            engine.forwardPass(frame.mode, frame.trace.before, example).prediction,
            engine.forwardPass(frame.mode, frame.trace.after, example).prediction,
            t
          )
        })) : []
      };
    }
    return {
      grid: sampleGrid(frame.mode, frame.parameters, resolution),
      examples: frame.examples ? examplePredictions(frame.mode, frame.parameters, frame.examples) : []
    };
  }

  function project(point, camera, width, height) {
    const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw);
    const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
    const x1 = point.x * cy - point.z * sy;
    const z1 = point.x * sy + point.z * cy;
    const y1 = point.y * cp - z1 * sp;
    const z2 = point.y * sp + z1 * cp + 4.2;
    const perspective = camera.zoom * 450 / z2;
    return {
      x: width / 2 + x1 * perspective,
      y: height * 0.72 - y1 * perspective,
      z: z2,
      scale: perspective
    };
  }

  function worldPoint(point) {
    return {
      x: point.input1 * 2 - 1,
      y: point.prediction * 1.8,
      z: (point.input2 * 2 - 1) * 1.05
    };
  }

  function targetPoint(example) {
    return {
      x: example.input1 * 2 - 1,
      y: example.target * 1.8,
      z: (example.input2 * 2 - 1) * 1.05
    };
  }

  function quadColor(prediction) {
    const p = clamp(prediction, 0, 1);
    const r = Math.round(241 + (88 - 241) * p);
    const g = Math.round(171 + (189 - 171) * p);
    const b = Math.round(103 + (240 - 103) * p);
    return `rgba(${r},${g},${b},0.56)`;
  }

  function drawGlow(ctx, x, y, radius, colour) {
    const gradient = ctx.createRadialGradient(x, y, 0, x, y, radius);
    gradient.addColorStop(0, colour);
    gradient.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  }

  function drawSurface(ctx, canvas, frame, state, reducedMotion) {
    const width = canvas.width, height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#07121f';
    ctx.fillRect(0, 0, width, height);

    const gradient = ctx.createRadialGradient(width * 0.5, height * 0.32, 40, width * 0.5, height * 0.5, width * 0.7);
    gradient.addColorStop(0, 'rgba(30,80,120,0.18)');
    gradient.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, width, height);

    const t = reducedMotion ? 1 : state.progress;
    const surface = buildSurface(frame, state.resolution, t);
    const projected = surface.grid.map(row => row.map(point => ({ raw: point, world: worldPoint(point), screen: project(worldPoint(point), state.camera, width, height) })));

    const quads = [];
    for (let z = 0; z < projected.length - 1; z++) {
      for (let x = 0; x < projected[z].length - 1; x++) {
        const a = projected[z][x], b = projected[z][x + 1], c = projected[z + 1][x + 1], d = projected[z + 1][x];
        const averageDepth = (a.screen.z + b.screen.z + c.screen.z + d.screen.z) / 4;
        const averagePrediction = (a.raw.prediction + b.raw.prediction + c.raw.prediction + d.raw.prediction) / 4;
        quads.push({ a, b, c, d, averageDepth, averagePrediction });
      }
    }
    quads.sort((left, right) => right.averageDepth - left.averageDepth);

    for (const quad of quads) {
      ctx.fillStyle = quadColor(quad.averagePrediction);
      ctx.strokeStyle = `rgba(180, 224, 255, ${0.1 + quad.averagePrediction * 0.35})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(quad.a.screen.x, quad.a.screen.y);
      ctx.lineTo(quad.b.screen.x, quad.b.screen.y);
      ctx.lineTo(quad.c.screen.x, quad.c.screen.y);
      ctx.lineTo(quad.d.screen.x, quad.d.screen.y);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    // Base plane and axes.
    const planeCorners = [
      { x: -1, y: 0, z: -1.05 }, { x: 1, y: 0, z: -1.05 },
      { x: 1, y: 0, z: 1.05 }, { x: -1, y: 0, z: 1.05 }
    ].map(point => project(point, state.camera, width, height));
    ctx.strokeStyle = 'rgba(120,170,215,0.45)';
    ctx.setLineDash([5, 6]);
    ctx.beginPath();
    ctx.moveTo(planeCorners[0].x, planeCorners[0].y);
    for (let i = 1; i < planeCorners.length; i++) ctx.lineTo(planeCorners[i].x, planeCorners[i].y);
    ctx.closePath();
    ctx.stroke();
    ctx.setLineDash([]);

    const origin = project({ x: -1.18, y: 0, z: 1.17 }, state.camera, width, height);
    const axisX = project({ x: 1.18, y: 0, z: 1.17 }, state.camera, width, height);
    const axisZ = project({ x: -1.18, y: 0, z: -1.17 }, state.camera, width, height);
    const axisY = project({ x: -1.18, y: 1.92, z: 1.17 }, state.camera, width, height);
    ctx.strokeStyle = 'rgba(120,170,215,0.55)';
    ctx.lineWidth = 1.2;
    for (const endpoint of [axisX, axisZ, axisY]) {
      ctx.beginPath();
      ctx.moveTo(origin.x, origin.y);
      ctx.lineTo(endpoint.x, endpoint.y);
      ctx.stroke();
    }
    ctx.fillStyle = '#cde0f3';
    ctx.font = '12px system-ui';
    ctx.fillText('Input 1', axisX.x + 8, axisX.y + 12);
    ctx.fillText('Input 2', axisZ.x + 8, axisZ.y + 12);
    ctx.fillText('Prediction', axisY.x + 8, axisY.y + 4);

    // Target posts and example predictions.
    const posts = surface.examples.map(example => {
      const base = project({ x: example.input1 * 2 - 1, y: 0, z: (example.input2 * 2 - 1) * 1.05 }, state.camera, width, height);
      const predicted = project(worldPoint(example), state.camera, width, height);
      const target = project(targetPoint(example), state.camera, width, height);
      return { example, base, predicted, target, depth: (predicted.z + target.z) / 2 };
    }).sort((left, right) => right.depth - left.depth);

    for (const post of posts) {
      const targetColour = post.example.target >= 0.5 ? '#58bdf0' : '#f1ab67';
      ctx.strokeStyle = 'rgba(255,255,255,0.18)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(post.base.x, post.base.y);
      ctx.lineTo(post.target.x, post.target.y);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(130,220,173,0.75)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(post.base.x, post.base.y);
      ctx.lineTo(post.predicted.x, post.predicted.y);
      ctx.stroke();

      drawGlow(ctx, post.target.x, post.target.y, 15, post.example.target >= 0.5 ? 'rgba(88,189,240,0.32)' : 'rgba(241,171,103,0.28)');
      ctx.fillStyle = targetColour;
      ctx.beginPath();
      ctx.arc(post.target.x, post.target.y, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#0c1728';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      drawGlow(ctx, post.predicted.x, post.predicted.y, 18, 'rgba(128,216,173,0.34)');
      ctx.fillStyle = '#80d8ad';
      ctx.beginPath();
      ctx.arc(post.predicted.x, post.predicted.y, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#05273b';
      ctx.stroke();

      ctx.fillStyle = '#dce8f4';
      ctx.font = '11px system-ui';
      ctx.fillText(`${post.example.input1}, ${post.example.input2}`, post.base.x + 8, post.base.y - 6);
    }

    // HUD.
    ctx.fillStyle = '#dce8f4';
    ctx.font = '600 13px system-ui';
    const title = frame.mode === 'hidden-xor' ? 'Hidden-layer XOR prediction surface' : frame.mode === 'xor' ? 'Single-neuron XOR prediction surface' : frame.mode === 'or' ? 'OR prediction surface' : 'Single-neuron response surface';
    ctx.fillText(title, 20, 26);
    ctx.font = '12px system-ui';
    ctx.fillStyle = '#9eb1c8';
    const subtitle = frame.phase === 'update' && frame.trace ? `Morphing from pre-update to post-update surface · ${(t * 100).toFixed(0)}%` : 'Height = prediction. Posts mark training examples.';
    ctx.fillText(subtitle, 20, 46);

    const panelWidth = 208, panelHeight = 104;
    const panelX = width - panelWidth - 20, panelY = 18;
    ctx.fillStyle = '#091623';
    ctx.strokeStyle = 'rgba(74,101,133,0.7)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(panelX, panelY, panelWidth, panelHeight, 10);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#dce8f4';
    ctx.font = '600 12px system-ui';
    ctx.fillText('Legend', panelX + 14, panelY + 20);
    ctx.font = '11px system-ui';

    const rows = [
      { label: 'Surface: prediction near 1', colours: ['#58bdf0'] },
      { label: 'Surface: prediction near 0', colours: ['#f1ab67'] },
      { label: 'Post: current prediction', colours: ['#80d8ad'] },
      { label: 'Post: target', colours: ['#58bdf0', '#f1ab67'] }
    ];
    rows.forEach((row, index) => {
      const y = panelY + 40 + index * 17;
      const swatchWidth = 10 / row.colours.length;
      row.colours.forEach((colour, i) => {
        ctx.fillStyle = colour;
        ctx.fillRect(panelX + 14 + i * swatchWidth, y - 9, swatchWidth, 10);
      });
      ctx.fillStyle = '#9eb1c8';
      ctx.fillText(row.label, panelX + 32, y);
    });

    if (!reducedMotion && frame.phase === 'update' && frame.trace) {
      drawGlow(ctx, width * 0.5, 64, 28, 'rgba(128,216,173,0.14)');
    }
  }

  function create(canvas) {
    const ctx = canvas.getContext('2d');
    const reduceMotion = root.matchMedia ? root.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false, addEventListener() {} };
    const state = {
      camera: { yaw: -0.55, pitch: -0.28, zoom: 1 },
      resolution: 15,
      frame: null,
      visible: true,
      paused: false,
      progress: 1,
      start: 0,
      animation: null,
      drag: null,
      duration: 760
    };

    function stopAnimation() {
      if (state.animation !== null) {
        cancelAnimationFrame(state.animation);
        state.animation = null;
      }
    }
    function draw() {
      if (!state.frame || !state.visible) return;
      drawSurface(ctx, canvas, state.frame, state, reduceMotion.matches);
    }
    function animate(now) {
      if (!state.frame || state.paused || !state.visible) return;
      const phase = state.frame.phase;
      state.progress = phase === 'update' && state.frame.trace ? clamp((now - state.start) / state.duration, 0, 1) : 1;
      draw();
      if (state.progress < 1 && !reduceMotion.matches) state.animation = requestAnimationFrame(animate);
      else state.animation = null;
    }
    function setFrame(frame) {
      const changed = !state.frame || frame.trace !== state.frame.trace || frame.phase !== state.frame.phase || frame.mode !== state.frame.mode || frame.parameters !== state.frame.parameters;
      state.frame = frame;
      if (changed) {
        stopAnimation();
        state.progress = frame.phase === 'update' && frame.trace && frame.animate && !reduceMotion.matches ? 0 : 1;
        state.start = performance.now();
      }
      draw();
      if (state.progress < 1 && !state.paused && state.visible && state.animation === null) {
        state.animation = requestAnimationFrame(animate);
      }
    }
    function setPaused(value) {
      state.paused = value;
      stopAnimation();
      if (!value && state.progress < 1 && state.visible) {
        state.start = performance.now() - state.progress * state.duration;
        state.animation = requestAnimationFrame(animate);
      }
    }
    function setVisible(value) {
      state.visible = value;
      stopAnimation();
      if (value) {
        draw();
        if (!state.paused && state.progress < 1) {
          state.start = performance.now() - state.progress * state.duration;
          state.animation = requestAnimationFrame(animate);
        }
      }
    }
    function rotate(yaw, pitch) {
      state.camera.yaw = clamp(state.camera.yaw + yaw, -1.45, 1.45);
      state.camera.pitch = clamp(state.camera.pitch + pitch, -0.9, 0.45);
      draw();
    }
    function zoom(factor) {
      state.camera.zoom = clamp(state.camera.zoom * factor, 0.58, 1.8);
      draw();
    }
    function reset() {
      Object.assign(state.camera, { yaw: -0.55, pitch: -0.28, zoom: 1 });
      draw();
    }

    canvas.addEventListener('pointerdown', event => {
      if (event.button !== 0) return;
      state.drag = { x: event.clientX, y: event.clientY };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener('pointermove', event => {
      if (!state.drag) return;
      const dx = event.clientX - state.drag.x;
      const dy = event.clientY - state.drag.y;
      state.drag.x = event.clientX;
      state.drag.y = event.clientY;
      rotate(dx * 0.0075, dy * 0.006);
    });
    const finish = () => { state.drag = null; };
    canvas.addEventListener('pointerup', finish);
    canvas.addEventListener('pointercancel', finish);
    if (typeof ResizeObserver === 'function') new ResizeObserver(draw).observe(canvas);

    return { setFrame, setPaused, setVisible, rotate, zoom, reset };
  }

  const api = Object.freeze({ sampleGrid, interpolatedGrid, buildSurface, project, create });
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.LearningSurface = api;
})(globalThis);
