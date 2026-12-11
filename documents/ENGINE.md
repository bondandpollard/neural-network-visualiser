# Neural Network Engine — v1.0.0

**Date:** 11 December 2026

## Purpose

The independent mathematical engine implements the four demonstrations specified in the project README, using the algorithms and training order of the [AI C++ reference project](https://github.com/bondandpollard/ai). There is no DOM, graphics, timing or external library dependency. The existing C++ repository is not modified.

## Files

- `js/neural-network-engine.js` — numerical engine and training session.
- `test/neural-network.test.js` — automated Node.js regression tests.

From the repository root, run:

```bash
node --test test/neural-network.test.js
```

Node.js 22 was used for verification. No npm installation is required. The engine supports CommonJS in Node and exposes `NeuralNetwork` when loaded as a classic browser script.

## Demonstrations and usage

```js
const nn = require('./js/neural-network-engine.js');
const session = new nn.TrainingSession('hidden-xor');
session.trainEpochs(5000);
console.log(session.evaluate());
```

Supported modes: `neuron`, `or`, `xor`, `hidden-xor`. Defaults reproduce the published C++ examples. For the single neuron the default example is (1, 0), target 1. The user may supply a different single example, initial parameters or a positive learning rate in the constructor. Inputs and targets are restricted to finite values in [0, 1] in this educational implementation.

```js
const session = new nn.TrainingSession('neuron', {
  parameters: { output: { weight1: 0.8, weight2: -0.4, bias: -0.1 } },
  examples: [{ input1: 1, input2: 0, target: 1 }],
  learningRate: 0.1
});
const step = session.stepExample();
console.log(step.forward, step.backward, step.changes);
```

## Mathematical interface

| Function | Responsibility |
| --- | --- |
| `defaultParameters(mode)` | Independent initial parameter copy |
| `dataset(mode)` | Fixed training examples in reference order |
| `sigmoid(z)`, `sigmoidDerivative(p)` | Activation and local slope |
| `squaredError(p,t)`, `lossSlope(p,t)` | Final loss and its derivative |
| `forwardPass(mode, parameters, example)` | Contributions, weighted sums, activations and final loss |
| `backwardPass(mode, parameters, forward)` | Local slopes and parameter gradients; caller must supply the parameters used in the forward pass |
| `updateParameters(mode, parameters, gradients, learningRate)` | Parameter changes and new parameters without modifying inputs |
| `trainExample(mode, parameters, example, learningRate)` | Safe combined operation returning the complete calculation trace |
| `evaluate(mode, parameters, examples)` | Read-only classification and mean loss |

A parameter set contains `output` and, in hidden-layer mode, `hidden1` and `hidden2`. Each neuron contains `weight1`, `weight2` and `bias`. The training trace contains `before`, `forward`, `backward`, `changes` and `after`, so the renderers can represent genuine numerical contributions, derivative propagation and parameter updates without implementing its own mathematics. Only the final output has a target and loss. All gradients use the original parameter snapshot.

## Training session

- `stepExample()` completes one example and returns its trace, epoch and example index. `epochLoss` is null until the final example in the epoch.
- `stepEpoch()` completes the current epoch, including any already-processed examples.
- `trainEpochs(count)` completes that number of epochs (the first can be a partial epoch). For interactive use, the application controller calls short batches rather than blocking the browser with long runs.
- `state()` provides copied parameters, counters and latest completed epoch loss.
- `history()` returns a copy of completed epoch losses.
- `evaluate()` and `inspect(example)` do not update the network.
- `setLearningRate(value)` changes the rate between complete examples.
- `reset()` restores the constructor's parameters, learning rate and zero training history. A different initialisation can be supplied by creating a new session.

The session does not implement GUI animation, timers or pause buttons. Stopping calls to `stepExample()` preserves the training cursor. The application controller stages the trace for display, commits each example once, and discards pending calculations when new parameters are applied. The immutable-by-convention trace snapshots permit stage-by-stage display; the session commits each example atomically. Manual parameter editing and UI pause/resume are implemented in the controller.

## Verification results

All 27 automated Node.js tests passed. The numerical checks include central finite differences for every parameter on every OR/XOR/hidden-XOR example (60 comparisons), C++ published reference outputs, deterministic stepping, reset, read-only evaluation, invalid input and browser-script loading in an isolated JavaScript context. The last test is not a real-browser acceptance test.

For hidden-layer XOR, using the documented initial parameters and learning rate 0.1:

| Quantity | C++ published | JavaScript |
| --- | ---: | ---: |
| Epoch 1 average loss | 0.257905 | 0.2579046591 |
| Epoch 5000 average loss | 0.00406541 | 0.0040654085 |
| Prediction (0,0) | 0.0704146 | 0.0704145670 |
| Prediction (0,1) | 0.936063 | 0.9360634661 |
| Prediction (1,0) | 0.942592 | 0.9425922712 |
| Prediction (1,1) | 0.0623882 | 0.0623882321 |

All differences are within the agreed absolute tolerance of 0.000001. All four examples are correctly classified. OR learns all four examples in 1000 epochs; the single-neuron XOR model cannot classify all four. Symmetric hidden-layer initialisation is also tested as an example of unsuccessful training. These are training-set evaluations, not tests of generalisation.

The comparison uses the published rounded C++ results, not a newly compiled execution of the C++ reference. The engine itself has no browser interface; the completed application supplies controls, 2D and 3D rendering, and browser regression testing independently.

## Integration

The mathematical engine has remained unchanged since Stage 1. The completed application uses its calculation traces and read-only forward passes to render the network, prediction surface and supporting charts. See [VISUALISER.md](VISUALISER.md) for the complete application's regression results and [USER_GUIDE.md](USER_GUIDE.md) for operating instructions.
