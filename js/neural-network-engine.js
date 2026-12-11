/*
 * How Neural Networks Learn — mathematical engine, v0.1
 * Reference: https://github.com/bondandpollard/ai (Ian Bond, 2026).
 * Implements sigmoid neurons, squared error, backpropagation and sequential
 * stochastic gradient descent. No DOM, renderer, timing or external libraries.
 */
(function (root, factory) {
  'use strict';
  const engine = factory();
  if (typeof module === 'object' && module.exports) module.exports = engine;
  else root.NeuralNetwork = engine;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const MODES = Object.freeze(['neuron', 'or', 'xor', 'hidden-xor']);
  const PARAMETER_NAMES = ['weight1', 'weight2', 'bias'];
  const SINGLE = { output: { weight1: 0.8, weight2: -0.4, bias: -0.1 } };
  const HIDDEN = {
    hidden1: { weight1: 0.8, weight2: -0.4, bias: -0.1 },
    hidden2: { weight1: -0.3, weight2: 0.6, bias: 0.2 },
    output: { weight1: 0.7, weight2: -0.5, bias: 0.1 }
  };

  function finite(value, name) {
    if (!Number.isFinite(value)) throw new RangeError(`${name} must be a finite number`);
    return value;
  }

  function checkMode(mode) {
    if (!MODES.includes(mode)) throw new RangeError(`Unknown demonstration: ${mode}`);
  }

  function neuronNames(mode) {
    checkMode(mode);
    return mode === 'hidden-xor' ? ['hidden1', 'hidden2', 'output'] : ['output'];
  }

  function copyParameters(mode, parameters) {
    const copy = {};
    for (const name of neuronNames(mode)) {
      if (!parameters || !parameters[name]) throw new TypeError(`Missing neuron: ${name}`);
      copy[name] = {};
      for (const key of PARAMETER_NAMES) {
        copy[name][key] = finite(parameters[name][key], `${name}.${key}`);
      }
    }
    return copy;
  }

  function defaultParameters(mode) {
    return copyParameters(mode, mode === 'hidden-xor' ? HIDDEN : SINGLE);
  }

  function copyExample(example) {
    if (!example) throw new TypeError('Training example required');
    const result = {};
    for (const name of ['input1', 'input2', 'target']) {
      const value = finite(example[name], name);
      if (value < 0 || value > 1) throw new RangeError(`${name} must be between 0 and 1`);
      result[name] = value;
    }
    return result;
  }

  function dataset(mode) {
    checkMode(mode);
    if (mode === 'neuron') return [{ input1: 1, input2: 0, target: 1 }];
    // Fixed order is significant: the C++ program updates after every example.
    return [[0, 0], [0, 1], [1, 0], [1, 1]].map(([input1, input2]) => ({
      input1, input2,
      target: mode === 'or' ? Number(input1 || input2) : Number(input1 !== input2)
    }));
  }

  function checkLearningRate(value) {
    finite(value, 'learningRate');
    if (value <= 0) throw new RangeError('learningRate must be positive');
    return value;
  }

  // The sigmoid and its derivative use the same formula as the C++ programs.
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function sigmoidDerivative(prediction) { return prediction * (1 - prediction); }
  function squaredError(prediction, target) { return (target - prediction) ** 2; }
  function lossSlope(prediction, target) { return 2 * (prediction - target); }

  function forwardNeuron(input1, input2, p) {
    const contribution1 = finite(input1 * p.weight1, 'contribution1');
    const contribution2 = finite(input2 * p.weight2, 'contribution2');
    const weightedSum = finite(contribution1 + contribution2 + p.bias, 'weightedSum');
    return { input1, input2, contribution1, contribution2, bias: p.bias,
      weightedSum, prediction: sigmoid(weightedSum) };
  }

  // Hidden neurons do not have their own targets or losses.
  function forwardPass(mode, parameters, example) {
    const p = copyParameters(mode, parameters);
    const e = copyExample(example);
    const neurons = {};
    if (mode === 'hidden-xor') {
      neurons.hidden1 = forwardNeuron(e.input1, e.input2, p.hidden1);
      neurons.hidden2 = forwardNeuron(e.input1, e.input2, p.hidden2);
      neurons.output = forwardNeuron(neurons.hidden1.prediction, neurons.hidden2.prediction, p.output);
    } else {
      neurons.output = forwardNeuron(e.input1, e.input2, p.output);
    }
    const prediction = neurons.output.prediction;
    return { neurons, prediction, target: e.target, loss: squaredError(prediction, e.target) };
  }

  // dL/dp is the derivative of the final network loss, including at hidden nodes.
  function backpropagateNeuron(result, dLdp) {
    const predictionSlope = sigmoidDerivative(result.prediction);
    const weightedSumSlope = finite(dLdp * predictionSlope, 'weightedSumSlope');
    return {
      lossSlope: dLdp, predictionSlope, weightedSumSlope,
      gradients: {
        weight1: weightedSumSlope * result.input1,
        weight2: weightedSumSlope * result.input2,
        bias: weightedSumSlope
      }
    };
  }

  function backwardPass(mode, parameters, forward) {
    const p = copyParameters(mode, parameters);
    const output = backpropagateNeuron(forward.neurons.output, lossSlope(forward.prediction, forward.target));
    const neurons = { output };
    // Use the original output weights, never weights already updated by descent.
    if (mode === 'hidden-xor') {
      neurons.hidden1 = backpropagateNeuron(forward.neurons.hidden1,
        finite(output.weightedSumSlope * p.output.weight1, 'hidden1 lossSlope'));
      neurons.hidden2 = backpropagateNeuron(forward.neurons.hidden2,
        finite(output.weightedSumSlope * p.output.weight2, 'hidden2 lossSlope'));
    }
    const gradients = {};
    for (const name of neuronNames(mode)) gradients[name] = { ...neurons[name].gradients };
    return { neurons, gradients };
  }

  // Return new parameters; do not mutate parameters used to calculate gradients.
  function updateParameters(mode, parameters, gradients, learningRate = 0.1) {
    const p = copyParameters(mode, parameters);
    checkLearningRate(learningRate);
    const g = copyParameters(mode, gradients);
    const changes = {};
    const updated = {};
    for (const name of neuronNames(mode)) {
      changes[name] = {};
      updated[name] = {};
      for (const key of PARAMETER_NAMES) {
        changes[name][key] = finite(-learningRate * g[name][key], 'parameter change');
        updated[name][key] = finite(p[name][key] + changes[name][key], 'updated parameter');
      }
    }
    return { parameters: updated, changes };
  }

  // One example: preserve every stage for the future renderer and inspector.
  function trainExample(mode, parameters, example, learningRate = 0.1) {
    checkLearningRate(learningRate);
    const before = copyParameters(mode, parameters);
    const e = copyExample(example);
    const forward = forwardPass(mode, before, e);
    const backward = backwardPass(mode, before, forward);
    const update = updateParameters(mode, before, backward.gradients, learningRate);
    return { example: e, learningRate, before, forward, backward,
      changes: update.changes, after: update.parameters };
  }

  // Evaluation is a separate, read-only operation using one fixed parameter set.
  function evaluate(mode, parameters, examples = dataset(mode)) {
    if (!Array.isArray(examples) || examples.length === 0) throw new RangeError('Non-empty dataset required');
    const rows = examples.map(example => {
      const e = copyExample(example);
      const r = forwardPass(mode, parameters, e);
      const classification = Number(r.prediction >= 0.5);
      return { ...e, prediction: r.prediction, loss: r.loss, classification,
        correct: classification === e.target };
    });
    return { rows, averageLoss: rows.reduce((sum, row) => sum + row.loss, 0) / rows.length,
      correctCount: rows.filter(row => row.correct).length };
  }

  // A session advances only on explicit calls. No clocks or animation state.
  // Pause simply means not calling stepExample; resume continues at the same cursor.
  class TrainingSession {
    #mode; #initial; #parameters; #examples; #initialRate; #rate;
    #epoch = 0; #cursor = 0; #lossSum = 0; #history = []; #steps = 0;

    constructor(mode, options = {}) {
      checkMode(mode);
      this.#mode = mode;
      this.#initial = copyParameters(mode, options.parameters ?? defaultParameters(mode));
      this.#initialRate = checkLearningRate(options.learningRate ?? 0.1);
      const examples = options.examples ?? dataset(mode);
      if (!Array.isArray(examples) || !examples.length) throw new RangeError('Non-empty dataset required');
      // Only single-neuron mode permits an alternative example. Preserve truth-table order otherwise.
      if (options.examples !== undefined && (mode !== 'neuron' || examples.length !== 1)) {
        throw new RangeError('Custom examples are supported only for single-neuron mode');
      }
      this.#examples = examples.map(copyExample);
      this.reset();
    }

    reset() {
      this.#parameters = copyParameters(this.#mode, this.#initial);
      this.#rate = this.#initialRate;
      this.#epoch = this.#cursor = this.#lossSum = this.#steps = 0;
      this.#history = [];
      return this.state();
    }

    // Change learning rate only between complete example updates.
    setLearningRate(value) { this.#rate = checkLearningRate(value); }

    state() {
      return { mode: this.#mode, parameters: copyParameters(this.#mode, this.#parameters),
        learningRate: this.#rate, completedEpochs: this.#epoch, nextExample: this.#cursor,
        examplesPerEpoch: this.#examples.length, completedExamples: this.#steps,
        partialEpochLossSum: this.#lossSum,
        lastEpochLoss: this.#history.length ? this.#history[this.#history.length - 1] : null };
    }

    history() { return this.#history.slice(); }
    evaluate() { return evaluate(this.#mode, this.#parameters, this.#examples); }
    inspect(example) { return forwardPass(this.#mode, this.#parameters, example); }

    stepExample() {
      const trace = trainExample(this.#mode, this.#parameters, this.#examples[this.#cursor], this.#rate);
      const epoch = this.#epoch + 1;
      const exampleIndex = this.#cursor;
      this.#parameters = copyParameters(this.#mode, trace.after);
      this.#lossSum += trace.forward.loss;
      this.#cursor++;
      this.#steps++;
      let epochLoss = null;
      if (this.#cursor === this.#examples.length) {
        epochLoss = this.#lossSum / this.#examples.length;
        this.#history.push(epochLoss);
        this.#epoch++;
        this.#cursor = 0;
        this.#lossSum = 0;
      }
      return { ...trace, epoch, exampleIndex, epochLoss };
    }

    // Complete the current epoch, including any examples already processed.
    stepEpoch() {
      let trace;
      do { trace = this.stepExample(); } while (trace.epochLoss === null);
      return trace;
    }

    trainEpochs(count) {
      if (!Number.isSafeInteger(count) || count < 0) throw new RangeError('Epoch count must be a non-negative safe integer');
      // Caller chooses batch size; a browser controller should use short batches.
      for (let i = 0; i < count; i++) this.stepEpoch();
      return this.state();
    }
  }

  return Object.freeze({ MODES, defaultParameters, dataset, sigmoid, sigmoidDerivative,
    squaredError, lossSlope, forwardPass, backwardPass, updateParameters, trainExample,
    evaluate, TrainingSession });
});
