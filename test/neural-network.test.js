/* Stage 1 numerical regression tests. Run: node --test test/neural-network.test.js */
'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const nn = require('../js/neural-network-engine.js');
const close = (actual, expected, tolerance = 1e-10) => {
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
    `${actual} differs from ${expected} by more than ${tolerance}`);
};
const example = { input1: 1, input2: 0, target: 1 };
const clone = value => JSON.parse(JSON.stringify(value));

test('truth-table order and targets match the C++ examples', () => {
  assert.deepEqual(nn.dataset('or').map(e => [e.input1, e.input2, e.target]),
    [[0,0,0],[0,1,1],[1,0,1],[1,1,1]]);
  assert.deepEqual(nn.dataset('xor').map(e => e.target), [0,1,1,0]);
  assert.deepEqual(nn.dataset('hidden-xor'), nn.dataset('xor'));
  assert.deepEqual(nn.dataset('neuron'), [example]);
});
test('reference initial parameters are independent copies', () => {
  const p = nn.defaultParameters('hidden-xor');
  p.hidden1.weight1 = 99;
  assert.equal(nn.defaultParameters('hidden-xor').hidden1.weight1, 0.8);
});
test('sigmoid at zero and opposite arguments', () => {
  close(nn.sigmoid(0), 0.5);
  close(nn.sigmoid(2) + nn.sigmoid(-2), 1);
  assert.equal(nn.sigmoid(1000), 1);
  assert.equal(nn.sigmoid(-1000), 0);
});
test('sigmoid derivative agrees with a numerical central difference', () => {
  for (const z of [-3, 0, 0.7, 3]) {
    const h = 1e-5;
    close(nn.sigmoidDerivative(nn.sigmoid(z)), (nn.sigmoid(z+h)-nn.sigmoid(z-h))/(2*h), 1e-9);
  }
});
test('squared error and its derivative', () => {
  close(nn.squaredError(0.7, 1), 0.09);
  close(nn.lossSlope(0.7, 1), -0.6);
  const h = 1e-5;
  close(nn.lossSlope(0.7, 1), (nn.squaredError(0.7+h,1)-nn.squaredError(0.7-h,1))/(2*h), 1e-9);
});
test('single-neuron forward pass agrees with published C++ example', () => {
  const r = nn.forwardPass('neuron', nn.defaultParameters('neuron'), example);
  close(r.neurons.output.weightedSum, 0.7);
  close(r.prediction, 0.668188, 1e-6);
  close(r.loss, 0.110099, 1e-6);
  close(r.neurons.output.contribution1, 0.8);
  close(r.neurons.output.contribution2, 0);
});
test('hidden-layer forward pass matches independent scalar equations', () => {
  const p = nn.defaultParameters('hidden-xor');
  const r = nn.forwardPass('hidden-xor', p, example);
  const h1 = 1/(1+Math.exp(-0.7));
  const h2 = 1/(1+Math.exp(0.1));
  const o = 1/(1+Math.exp(-(0.7*h1-0.5*h2+0.1)));
  close(r.neurons.hidden1.prediction, h1);
  close(r.neurons.hidden2.prediction, h2);
  close(r.prediction, o);
  assert.equal('loss' in r.neurons.hidden1, false);
  assert.equal('target' in r.neurons.hidden2, false);
});
test('single-neuron gradients and update match direct scalar calculation', () => {
  const p = nn.defaultParameters('neuron');
  const s = nn.trainExample('neuron', p, example, 0.1);
  const a = 1/(1+Math.exp(-0.7));
  const delta = 2*(a-1)*a*(1-a);
  close(s.backward.gradients.output.weight1, delta);
  close(s.backward.gradients.output.weight2, 0);
  close(s.backward.gradients.output.bias, delta);
  close(s.after.output.weight1, 0.8-0.1*delta);
  close(s.after.output.bias, -0.1-0.1*delta);
});
for (const mode of ['or','xor','hidden-xor']) {
  test(`${mode}: every parameter gradient agrees with finite differences for every example`, () => {
    const p = nn.defaultParameters(mode);
    const h = 1e-5;
    for (const e of nn.dataset(mode)) {
      const step = nn.trainExample(mode,p,e);
      for (const name of Object.keys(p)) for (const key of Object.keys(p[name])) {
        const plus = clone(p), minus = clone(p);
        plus[name][key] += h; minus[name][key] -= h;
        const numeric = (nn.forwardPass(mode,plus,e).loss - nn.forwardPass(mode,minus,e).loss)/(2*h);
        close(step.backward.gradients[name][key], numeric, 1e-8);
      }
    }
  });
}
test('backward derivatives at both hidden neurons use original output weights', () => {
  const p = nn.defaultParameters('hidden-xor');
  const s = nn.trainExample('hidden-xor',p,example);
  const b = s.backward.neurons;
  close(b.hidden1.lossSlope,b.output.weightedSumSlope*p.output.weight1);
  close(b.hidden2.lossSlope,b.output.weightedSumSlope*p.output.weight2);
});
test('all nine updates use the same pre-update parameter snapshot', () => {
  const p = nn.defaultParameters('hidden-xor');
  const original = clone(p);
  const s = nn.trainExample('hidden-xor',p,example,0.25);
  assert.deepEqual(p,original);
  assert.deepEqual(s.before,original);
  for (const name of Object.keys(p)) for (const key of Object.keys(p[name])) {
    close(s.changes[name][key], -0.25*s.backward.gradients[name][key]);
    close(s.after[name][key], p[name][key]+s.changes[name][key]);
  }
});
test('first epoch averages pre-update losses, not final evaluation loss', () => {
  const s = new nn.TrainingSession('hidden-xor');
  const losses = [];
  for(let i=0;i<4;i++) {
    const t=s.stepExample();
    losses.push(t.forward.loss);
    assert.equal(t.exampleIndex,i);
    if(i<3) assert.equal(t.epochLoss,null);
  }
  close(s.state().lastEpochLoss,losses.reduce((a,b)=>a+b,0)/4);
  close(s.state().lastEpochLoss,0.257905,1e-6);
  assert.equal(s.state().completedEpochs,1);
  assert.notEqual(s.state().lastEpochLoss,s.evaluate().averageLoss);
});
test('OR learns all four classifications after 1000 epochs', () => {
  const s=new nn.TrainingSession('or');s.trainEpochs(1000);
  assert.equal(s.evaluate().correctCount,4);
  assert.ok(s.state().lastEpochLoss<0.02);
});
test('single neuron fails to learn all XOR cases after 5000 epochs', () => {
  const s=new nn.TrainingSession('xor');s.trainEpochs(5000);
  assert.ok(s.evaluate().correctCount<4);
});
test('5000-epoch hidden XOR matches published C++ predictions and average loss', () => {
  const s=new nn.TrainingSession('hidden-xor');s.trainEpochs(5000);
  const expected=[0.0704146,0.936063,0.942592,0.0623882];
  const result=s.evaluate();
  result.rows.forEach((r,i)=>close(r.prediction,expected[i],1e-6));
  close(s.state().lastEpochLoss,0.00406541,1e-6);
  assert.equal(result.correctCount,4);
  assert.equal(s.state().completedExamples,20000);
  assert.equal(s.history().length,5000);
});
test('zero initialisation preserves hidden symmetry and need not solve XOR', () => {
  const p=nn.defaultParameters('hidden-xor');
  for(const neuron of Object.values(p)) for(const k of Object.keys(neuron)) neuron[k]=0;
  const s=new nn.TrainingSession('hidden-xor',{parameters:p});s.trainEpochs(500);
  assert.deepEqual(s.state().parameters.hidden1,s.state().parameters.hidden2);
  assert.ok(s.evaluate().correctCount<4);
});
test('single steps, interrupted training and epoch batches are identical', () => {
  const a=new nn.TrainingSession('hidden-xor'), b=new nn.TrainingSession('hidden-xor');
  a.trainEpochs(25);
  for(let i=0;i<13;i++) b.stepExample();
  const paused=b.state(); b.evaluate(); b.inspect(example);
  assert.deepEqual(b.state(),paused);
  b.stepEpoch();b.trainEpochs(21);
  assert.deepEqual(a.state(),b.state());assert.deepEqual(a.history(),b.history());
});
test('reset restores initial parameters, rate, cursor and history', () => {
  const s=new nn.TrainingSession('or');const initial=s.state();
  s.stepExample();s.setLearningRate(0.2);s.trainEpochs(3);s.reset();
  assert.deepEqual(s.state(),initial);assert.deepEqual(s.history(),[]);
});
test('caller modifications to snapshots and traces cannot alter session', () => {
  const s=new nn.TrainingSession('hidden-xor');const t=s.stepExample();
  const state=s.state();state.parameters.output.bias=999;t.after.output.bias=999;
  assert.notEqual(s.state().parameters.output.bias,999);
  s.stepEpoch();const history=s.history();history[0]=999;
  assert.notEqual(s.history()[0],999);
});
test('evaluation at prediction 0.5 classifies as 1 and is read-only', () => {
  const p={output:{weight1:0,weight2:0,bias:0}};const orig=clone(p);
  const r=nn.evaluate('xor',p);
  assert.ok(r.rows.every(row=>row.classification===1));
  assert.deepEqual(p,orig);close(r.averageLoss,0.25);
});
test('custom single example and learning rate are respected', () => {
  const e={input1:0.3,input2:0.7,target:0};
  const s=new nn.TrainingSession('neuron',{examples:[e],learningRate:0.2});
  const t=s.stepExample();assert.deepEqual(t.example,e);assert.equal(t.learningRate,0.2);
  assert.equal(s.state().completedEpochs,1);
});
test('rejects invalid mode, nonfinite parameters, missing parameters and invalid inputs', () => {
  assert.throws(()=>new nn.TrainingSession('other'),RangeError);
  assert.throws(()=>new nn.TrainingSession('or',{parameters:{output:{weight1:Infinity,weight2:0,bias:0}}}),RangeError);
  assert.throws(()=>nn.forwardPass('or',{},example),TypeError);
  assert.throws(()=>nn.forwardPass('or',nn.defaultParameters('or'),{...example,input1:2}),RangeError);
  assert.throws(()=>nn.forwardPass('or',nn.defaultParameters('or'),{...example,target:NaN}),RangeError);
  assert.throws(()=>new nn.TrainingSession('xor',{examples:[example]}),RangeError);
});
test('rejects invalid rate and epoch count without changing training state', () => {
  const s=new nn.TrainingSession('or');const original=s.state();
  for(const v of [0,-1,Infinity,NaN,'0.1']) assert.throws(()=>s.setLearningRate(v),RangeError);
  for(const v of [-1,1.5,Infinity,NaN]) assert.throws(()=>s.trainEpochs(v),RangeError);
  assert.deepEqual(s.state(),original);
});
test('numeric overflow is reported rather than contaminating the network', () => {
  const p={output:{weight1:Number.MAX_VALUE,weight2:Number.MAX_VALUE,bias:0}};
  assert.throws(()=>nn.forwardPass('or',p,{input1:1,input2:1,target:1}),RangeError);
});
test('engine also loads as a classic browser script without CommonJS or DOM', () => {
  const fs = require('node:fs');
  const vm = require('node:vm');
  const context = vm.createContext({});
  vm.runInContext(fs.readFileSync(require.resolve('../js/neural-network-engine.js'),'utf8'), context);
  assert.equal(typeof context.NeuralNetwork.TrainingSession, 'function');
  close(vm.runInContext('new NeuralNetwork.TrainingSession("neuron").evaluate().rows[0].prediction',context),0.6681877721681662);
});
