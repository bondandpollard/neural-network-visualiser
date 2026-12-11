# How Neural Networks Learn

An interactive 3D exploration of artificial neural networks from first principles.

**Author:** Ian Bond — Bond & Pollard Ltd  
**Project:** `neural-network-visualiser`  
**Status:** v0.5 — educational content implemented; final acceptance and publication pending

## Quick start

Clone or download this repository and open `index.html` in a modern browser. No runtime libraries, build step or AI service are required. Use the **Start here** panel or read the [User Guide](documents/USER_GUIDE.md). The [engine](documents/ENGINE.md) and [visualiser](documents/VISUALISER.md) documents explain implementation and testing.

Run `node --test test/*.test.js` from the repository root. The optional browser regression script requires Python Playwright and Chromium. Public deployment is pending.

## 1. Introduction

This project aims to make the learning process of an artificial neural network visible and understandable, particularly to people who have little or no knowledge of calculus.

The application is inspired by Geoffrey Hinton's explanations of neural network learning and builds upon the mathematical foundations established in my [AI C++ demonstration project](https://github.com/bondandpollard/ai). That project implements artificial neurons, forward propagation, backpropagation and gradient descent from first principles, without machine-learning libraries.

Even when the calculations are understood individually, it can be difficult to visualise how changes to weights and biases collectively enable a network to learn. The purpose of this application is to bridge that gap through interactive graphics, animation and explanations supported by actual numerical calculations.

The visual presentation should have the appearance of a science-fiction computer interface, whilst depicting real science rather than simulated or predetermined learning. The neural network will actually train in the browser.

The existing C++ project will remain unchanged and independently usable. It will serve as the mathematical reference implementation for the new application.

## 2. Objectives and scope

Version 1 will demonstrate how a small feed-forward neural network learns a binary classification problem, culminating in the successful training of a two-input, two-hidden-neuron, one-output-neuron network on the XOR truth table.

The objectives are to:

- Make the learning process engaging through an animated, rotatable 3D network.
- Explain inputs, weights, biases, activation, loss, gradients and learning without requiring prior knowledge of calculus.
- Demonstrate why a single sigmoid neuron can learn OR but cannot classify all four XOR examples correctly.
- Show how a hidden layer enables the network to represent a non-linear decision boundary.
- Allow users to inspect the actual numerical calculations and relate them to the reference C++ code.
- Deliver a self-contained educational application that runs in a modern web browser without a server-side application, external AI services or machine-learning libraries.

This is an educational and technical portfolio project, not a commercial machine-learning product. Its educational effectiveness is a hypothesis to be assessed through user testing, not an established result.

## 3. Functional requirements

### 3.1 Demonstrations

The application will provide four progressively more advanced demonstrations corresponding to the existing C++ programs.

| Demonstration | Reference program | Purpose |
| --- | --- | --- |
| Single neuron | `nn_neuron.cpp` | Understand the effect of inputs, weights and bias on the output of a neuron. |
| Learn OR | `nn_or.cpp` | Observe a single neuron learning a linearly separable classification problem. |
| Attempt XOR | `nn_xor.cpp` | Observe the limitations of a single neuron, even with repeated training. |
| Learn XOR with a hidden layer | `nn_hidden_xor.cpp` | Observe a multilayer network learning a non-linearly separable classification problem. |

The single-neuron demonstration will allow direct experimentation with parameters and inspection of the calculations for one training example. Dataset-based demonstrations will allow repeated training on the relevant truth table.

### 3.2 Training controls

The user will be able to:

- Select a demonstration and restore its documented default parameters.
- Inspect and change initial weights, biases and learning rate before training or while paused.
- Select an input example for inspection without updating the parameters.
- Step through forward propagation, backpropagation and gradient descent for one training example.
- Complete a training example, complete an epoch or run training continuously.
- Pause, resume and reset training, and adjust the animation speed independently of the learning rate.
- Inspect the current epoch, training example, prediction, target, loss and parameter values.
- Compare predictions against all four training examples and monitor the average epoch loss over time.

Changes made to parameters or learning rate while paused must be applied at a well-defined training boundary. A partially calculated training step must not silently combine results from different parameter states. Manual parameter changes must be distinguishable from gradient descent updates; resetting the experiment starts a new training history.

Continuous training must use the same mathematical operations as single-step training. At higher speeds, the renderer may sample the training state rather than animate every calculation, but it must not alter the calculations or imply that skipped steps did not occur.

### 3.3 Three-dimensional network visualisation

The network should be presented in a dark, cinematic, interactive 3D scene. Neurons and their connections will be rendered with clear labels, readable values and meaningful visual effects. Users must be able to rotate and zoom the network and restore a default camera view.

Every educational visual effect must correspond to a real mathematical value or operation.

| Visual element | Mathematical meaning |
| --- | --- |
| Input node value | Actual input value. |
| Neuron brightness and numeric label | Sigmoid activation of the neuron. |
| Connection thickness | Magnitude of the connection weight, using a documented visual scale. |
| Connection colour | Sign of the connection weight, with a legend and numeric label. |
| Forward pulse | Contribution of the source activation multiplied by the connection weight. |
| Backward pulse | The actual derivative contribution propagated along a connection during backpropagation. |
| Weight change | The calculated gradient descent update. |
| Bias indicator | The neuron's current bias and its update. |
| Output error indicator | Difference between prediction and target, or loss, explicitly labelled. |

Forward propagation, backpropagation and parameter updates must be visually distinguishable. Backward pulses represent derivatives of the final loss, not a physical signal or a separate target sent to each hidden neuron. All gradients must be calculated using the parameters from the forward pass before any parameter is updated.

Users must be able to pause the animation and inspect a neuron or connection to see its actual values. Colours and visual effects must not be the sole means of conveying information. The diagram must remain usable without camera movement or continuous animation.

The network topology will remain fixed during each demonstration; learning changes its numerical parameters, not the number or physical position of neurons. Decorative effects must not suggest otherwise.

### 3.4 Supporting visualisations

Version 1 will include:

- A sigmoid curve illustrating how the weighted sum affects activation, with an optional tangent showing the local derivative.
- A loss chart showing the actual average loss encountered in each training epoch.
- A two-dimensional input-space view showing the four training examples and the current classification regions at a prediction threshold of 0.5.

The decision regions must be calculated from the current model, not drawn from the expected OR or XOR truth table. The XOR example with a hidden layer must not be depicted as a successful classification until the actual predictions satisfy the criterion.

The interactive 3D prediction surface was separately approved and implemented in v0.4. It samples the current network function; visual interpolation is not an additional training state. A parameter-space 3D loss landscape remains deferred.

### 3.5 Educational explanations

The explanations will follow the same order as the learning process:

1. Inputs, weights and biases.
2. Weighted sum and sigmoid activation.
3. Prediction, target and squared error loss.
4. Slopes and derivatives as measures of local sensitivity.
5. The chain rule as the combination of sensitivities along a calculation path.
6. Backpropagation as the calculation of loss gradients.
7. Gradient descent as the adjustment of weights and biases.
8. Dataset training, epochs and the limitation of a single neuron.
9. Hidden layers and learning XOR.

Each explanation should begin with an intuitive description, supported by graphics and actual values. Equations and corresponding C++ or JavaScript calculations will be available as optional detail. Calculus notation must not be a prerequisite for using the application.

## 4. Mathematical requirements

The implementation will preserve the algorithms, terminology and training order of the [C++ reference project](https://github.com/bondandpollard/ai).

For a neuron with two inputs:

```text
z = x1 * w1 + x2 * w2 + b
p = 1 / (1 + exp(-z))
```

For the output neuron, the squared error loss and its derivatives are:

```text
L     = (t - p)^2
dL/dp = 2 * (p - t)
dp/dz = p * (1 - p)
dL/dz = (dL/dp) * (dp/dz)
```

For a single neuron, the parameter gradients are:

```text
dL/dw1 = (dL/dz) * x1
dL/dw2 = (dL/dz) * x2
dL/db  = dL/dz
```

For a hidden neuron, the derivative of the final network loss with respect to its activation is obtained by multiplying the output neuron's weighted-sum derivative by the corresponding output weight. The hidden neuron's own sigmoid derivative is then applied using the chain rule. Only the output neuron has a target and a numerical loss.

Gradient descent updates each trainable parameter:

```text
new_parameter = old_parameter - learning_rate * gradient
```

The dataset is processed in the order specified by the reference programs. Parameters are updated after each training example (stochastic gradient descent). One epoch is one complete pass through the dataset. All nine gradients in the hidden-layer network are calculated before any of its parameters are updated.

The average epoch loss is the mean of the losses encountered during that epoch, before each training example's parameter update. A separate evaluation of the current model will calculate predictions and loss without changing any parameters. These two loss measurements must not be confused.

Successful classification is defined using a threshold of 0.5, with predictions at or above 0.5 classified as 1. Training success is dependent upon initial parameters, learning rate and architecture. Loss need not decrease at every update, and convergence is not guaranteed for arbitrary initialisation.

The demonstration evaluates the original training examples. It does not establish generalisation to unseen data or the learning capabilities of modern large-scale AI models.

## 5. Technical architecture

The application will use HTML, CSS and JavaScript, with an independent mathematical engine and separate rendering and user-interface components.

```text
User controls and educational explanations
                   |
       Application controller
                   |
        Neural network engine
                   |
    Calculated state and step results
         /          |          \
  3D network    Loss chart    Input-space view
```

The mathematical engine must not depend on the DOM, Canvas, the renderer or animation timing. It must be possible to execute and test it independently. The renderer will display the engine's calculated state and must not modify the trainable parameters.

A lightweight Canvas-based 3D projection is the proposed starting point. The choice of rendering implementation will be validated with a small prototype. No general-purpose graphics engine will be developed merely for this project. External runtime dependencies should be avoided unless a specific benefit justifies them.

The application will be served as static files. GitHub Pages is the intended public deployment platform. There will be no account creation, server-side storage, telemetry or external AI API requirement. Offline operation after downloading the files is desirable; if browser security restrictions require a local static HTTP server, the user guide will explain how to use one.

### 5.1 Proposed repository structure

```text
neural-network-visualiser/
├── .gitignore
├── README.md
├── LICENSE                         # Select licence before public release
├── index.html
├── css/
│   └── neural-network.css
├── js/
│   ├── neural-network-engine.js
│   ├── network-renderer.js
│   ├── network-3d.js
│   ├── learning-surface.js
│   └── application.js
├── documents/
│   ├── ENGINE.md
│   ├── VISUALISER.md
│   └── USER_GUIDE.md
└── test/
    ├── neural-network.test.js
    ├── network-3d.test.js
    ├── learning-surface.test.js
    └── visualiser-browser.test.py
```

This is an indicative structure, not a requirement to create empty files or additional abstractions. The application will reside at the repository root; a separate `web/` directory is unnecessary. Additional modules, including a surface renderer, will be introduced only if justified.

## 6. Regression testing

The JavaScript engine will be verified against the original C++ implementation. Automated tests should cover:

- Weighted sum, sigmoid, squared error and their derivatives.
- Forward propagation through the single-neuron and hidden-layer models.
- Parameter gradients, independently checked using finite differences.
- Backpropagation through both hidden neurons and the output neuron.
- Calculation of all gradients before any parameter update.
- One-step and one-epoch training results, including loss aggregation.
- Successful OR classification and the demonstrated limitations of a single neuron on XOR.
- The verified hidden-layer XOR training run.
- Deterministic reset, pause/resume equivalence, evaluation without parameter updates and invalid input handling.

Browser acceptance testing will verify the controls, rendering, displayed values, keyboard access, responsiveness and safe cancellation of continuous training. Single-step and continuous training must produce equivalent results when supplied with the same parameters and number of examples.

### 6.1 Reference acceptance test — hidden-layer XOR

Use the initial parameters documented in the C++ project's README:

| Neuron | Weight 1 | Weight 2 | Bias |
| --- | ---: | ---: | ---: |
| Hidden neuron 1 | 0.8 | -0.4 | -0.1 |
| Hidden neuron 2 | -0.3 | 0.6 | 0.2 |
| Output neuron | 0.7 | -0.5 | 0.1 |

Learning rate: `0.1`. Training epochs: `5000`.

| Input 1 | Input 2 | Target | Reference final prediction |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0.0704146 |
| 0 | 1 | 1 | 0.936063 |
| 1 | 0 | 1 | 0.942592 |
| 1 | 1 | 0 | 0.0623882 |

| Epoch | Reference average loss |
| ---: | ---: |
| 1 | 0.257905 |
| 5000 | 0.00406541 |

The JavaScript results must agree with the C++ reference values to within a documented numerical tolerance appropriate to the reference output precision (an initial absolute tolerance of `0.000001` is proposed for these published rounded results). More detailed reference results will be generated if necessary. All four predictions must be correctly classified.

These are published C++ reference results. The JavaScript engine reproduces them within the stated absolute tolerance; see [ENGINE.md](documents/ENGINE.md).

## 7. Incremental development plan

Development will follow Gall's Law: establish a simple working system, verify it, and introduce complexity incrementally.

| Stage | Deliverable | Completion criterion |
| --- | --- | --- |
| 1 | Mathematical engine | Independent engine passes numerical and C++ reference tests. |
| 2 | Basic interactive visualiser | Training controls, live values, loss chart and decision regions work without 3D. |
| 3 | Cinematic 3D network | Rotatable animated network accurately depicts forward propagation, backpropagation and parameter updates. |
| 4 | Learning surface (approved enhancement) | Rotatable 3D surface of actual predictions. |
| 5 | Educational explanations | Contextual explanations, optional mathematics and user guide. |
| 6 | Release and website integration | Regression and acceptance tests pass; documentation and deployment are complete. |

Stages 1–4 have been accepted by the developer; Stage 5 content awaits manual review. Each stage must leave a working, testable implementation. The basic visualiser is an independently usable fallback if 3D development proves disproportionate. It is not the intended final visual design; the animated 3D network remains a version 1 objective.

At the end of stage 2, establish a realistic time budget for completing the 3D view based on the prototype and other work priorities. If the budget is exceeded, reduce visual complexity rather than expand the project indefinitely. Optional enhancements will be considered separately after version 1.

## 8. Scope control

The following are outside version 1:

- Arbitrary network architectures, large datasets and general-purpose neural network training.
- Additional activation functions, optimisers or machine-learning frameworks.
- Large language models, GPU training and production AI infrastructure.
- User accounts, cloud storage, subscriptions and commercial product development.
- Photorealistic graphics, complex cinematic sequences and a general-purpose 3D engine.
- Full interactive 3D parameter-space loss landscapes. The prediction surface was separately approved.

A 3D loss landscape for two weights is only a slice through the full parameter space. Other parameters must be held fixed or their changes explicitly accounted for. In the nine-parameter XOR network, a two-dimensional parameter slice cannot represent the complete optimisation trajectory. Any future landscape must label these limitations and use the actual computed loss rather than an invented surface presented as the real model.

For any proposed enhancement, ask:

1. What concept does it teach?
2. Which actual mathematical quantity or process drives it?
3. Does it improve understanding compared with a simpler representation?
4. Is the additional development effort justified?

If an enhancement does not meet these criteria, it should be deferred or rejected. Visual appeal is valuable for attracting attention, but it does not by itself demonstrate improved learning. The project must not displace higher-priority work on Oracle training, APEX development or securing paid work without a deliberate decision.

## 9. Release acceptance criteria

Version 1 is complete when:

- [ ] All four demonstrations are implemented and usable.
- [ ] The mathematical engine passes the agreed automated regression tests.
- [ ] The hidden-layer XOR reference run matches the C++ results within tolerance.
- [ ] The single-neuron XOR demonstration accurately illustrates its architectural limitation.
- [ ] Play, pause, resume, reset and step controls operate correctly.
- [ ] The 3D network accurately reflects engine values and calculation stages, with an accessible static or reduced-motion mode.
- [ ] The loss chart, sigmoid view and decision regions reflect actual calculations.
- [ ] Users can inspect actual activations, weights, biases and gradients.
- [ ] Explanations are understandable without calculus and detailed mathematics is available where needed.
- [ ] Manual browser acceptance testing is complete, including at least one walkthrough by a learner unfamiliar with backpropagation where practicable. Feedback and limitations are recorded; no claim of educational effectiveness is made solely from technical tests.
- [ ] README, engine and visualiser technical documentation, and user guide reflect the delivered application.
- [ ] The licence is selected and the public deployment has been tested.
- [ ] Website links have been added and acceptance-tested.

## 10. Website integration

The intended GitHub Pages address, once enabled and verified, is:

```text
https://bondandpollard.github.io/neural-network-visualiser/
```

Add a launch button to the existing AI technical article and a concise entry on the Bond & Pollard Applications page. The new repository can be linked from that entry. Check existing Downloads content before deciding whether an amendment is necessary.

The application will be a demonstration hosted separately from the production ROTA and RUNOFF Index applications. The original `ai` C++ repository will remain unchanged.

## 11. References

- [AI — C++ neural network demonstrations](https://github.com/bondandpollard/ai), Ian Bond, 2026. Mathematical reference implementation and published numerical examples.
- Geoffrey Hinton's explanations of neural network learning — educational inspiration. No particular lecture is cited because the exact recording has not yet been identified.

## Author

Ian Bond  
Bond & Pollard Ltd  
2026
