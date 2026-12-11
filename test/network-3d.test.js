/* Stage 3: verify the renderer's data mapping without a browser or drawing. */
const test=require('node:test');
const assert=require('node:assert/strict');
const nn=require('../js/neural-network-engine.js');
const view=require('../js/network-3d.js');
const example={input1:1,input2:0,target:1};
const mode='hidden-xor', before=nn.defaultParameters(mode), trace=nn.trainExample(mode,before,example,.1);
const makeFrame=phase=>({mode,example,phase,trace,parameters:phase==='update'?trace.after:trace.before,forward:phase==='update'?nn.forwardPass(mode,trace.after,example):trace.forward});
const edges=view.geometry(mode).edges;
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-12,`${a} != ${b}`);
test('fixed 2–1 and 2–2–1 topology and connection mappings',()=>{
  for(const m of nn.MODES){const g=view.geometry(m);assert.equal(Object.keys(g.nodes).length,m===mode?5:3);assert.equal(g.edges.length,m===mode?6:2);for(const e of g.edges){assert.ok(g.nodes[e.source]);assert.ok(g.nodes[e.destination]);assert.ok(e.key==='weight1'||e.key==='weight2');}}
  assert.equal(new Set(edges.map(e=>e.id)).size,6);
});
test('perspective rotation and zoom transform coordinates but not topology',()=>{
  const original=view.geometry(mode),snapshot=JSON.stringify(original);const point=original.nodes.hidden1;
  const a=view.project(point,{yaw:0,pitch:0,zoom:1},800,420),b=view.project(point,{yaw:.5,pitch:.2,zoom:1},800,420),c=view.project(point,{yaw:0,pitch:0,zoom:1.4},800,420);
  assert.notDeepEqual(a,b);assert.ok(c.scale>a.scale);assert.equal(JSON.stringify(original),snapshot);
  for(const w of [300,800])for(const yaw of [-1.15,0,1.15])for(const pitch of [-.7,0,.7])for(const p of Object.values(original.nodes)){const q=view.project(p,{yaw,pitch,zoom:1.55},w,300);assert.ok(Object.values(q).every(Number.isFinite));assert.ok(q.scale>0);}
});
test('forward pulses equal actual signed weighted input contributions',()=>{
  const f=makeFrame('forward');for(const e of edges){const r=trace.forward.neurons[e.destination],i=e.key==='weight1'?1:2;near(view.pulseValue(e,f),r[`input${i}`]*trace.before[e.destination][e.key]);assert.equal(view.edgeValues(e,f).gradient,undefined);}
  near(view.pulseValue(edges.find(e=>e.source==='input2'),f),0);
});
test('backward pulses use the original weight and actual final-loss derivative',()=>{
  const f=makeFrame('backward');for(const e of edges){const b=trace.backward.neurons[e.destination];near(view.pulseValue(e,f),b.weightedSumSlope*trace.before[e.destination][e.key]);near(view.edgeValues(e,f).gradient,b.gradients[e.key]);assert.equal(view.edgeValues(e,f).change,undefined);}
  for(const id of ['hidden1','hidden2'])near(view.pulseValue(edges.find(e=>e.source===id),f),trace.backward.neurons[id].lossSlope);
});
test('update shows actual committed weights and trace changes, not mixed parameter states',()=>{
  const f=makeFrame('update');for(const e of edges){const v=view.edgeValues(e,f);assert.equal(v.weight,trace.after[e.destination][e.key]);assert.equal(v.before,trace.before[e.destination][e.key]);assert.equal(v.change,trace.changes[e.destination][e.key]);near(v.change,-.1*v.gradient);near(v.weight,v.before+v.change);assert.equal(view.pulseValue(e,f),undefined);}
});
test('read-only inspection has no stale gradients or pulses',()=>{
  const f={...makeFrame('forward'),phase:'inspect',trace:null};for(const e of edges){const v=view.edgeValues(e,f);assert.equal(v.gradient,undefined);assert.equal(v.change,undefined);assert.equal(view.pulseValue(e,f),undefined);}
});
test('render mappings never mutate the calculation trace or parameters',()=>{
  const snapshot=JSON.stringify(trace);for(const phase of ['forward','backward','update'])for(const e of edges){view.edgeValues(e,makeFrame(phase));view.pulseValue(e,makeFrame(phase));}assert.equal(JSON.stringify(trace),snapshot);
});
