# How Neural Networks Learn — User Guide

**Version:** 1.0.0 (11 December 2026)

This application demonstrates how a small artificial neural network learns through numerical calculations. It is inspired by Geoffrey Hinton's explanations of learning and uses the algorithms in Ian Bond's [C++ AI demonstration](https://github.com/bondandpollard/ai). No calculus, machine-learning libraries or AI services are required to use it.

## Getting started

**[Run How Neural Networks Learn online](https://bondandpollard.github.io/neural-network-visualiser/).** No installation is required.

Alternatively, download or clone the repository and open `index.html` in a modern browser. Keep the `css/` and `js/` folders in their original positions. JavaScript must be enabled. The downloaded application runs locally without internet access; an internet connection is needed to access the hosted application or external links. If local-file access is restricted, run `python -m http.server 8000` from the repository root and open `http://localhost:8000/`.

Read the visible introduction and running instructions in the Experiment section. Select a demonstration, leave the reference settings unchanged and click **Run training**. Choose Slow to observe each calculation or Fast to watch many training examples. Select **3D · learning surface** in the Network view to see the learned predictions change. Use **Reset experiment** to start again.

Expand **Start here: four short experiments** or any of the contextual educational panels for further guidance. The calculation inspector includes optional equations.

## Four experiments

| Demonstration | Suggested experiment | Expected result with reference defaults |
| --- | --- | --- |
| Single neuron | Step calculation three times | Prediction, gradients and one committed update become visible. |
| Learn OR | Fast, 1,000 epochs | All four examples correctly classified. |
| Attempt XOR | Fast, 5,000 epochs | Not all four examples can be correctly classified. |
| Hidden-layer XOR | Fast, 5,000 epochs, learning surface | All four examples correctly classified; opposite corners rise towards 1 or fall towards 0. |

### 1. A single artificial neuron

Start with the reference defaults: inputs 1 and 0, target 1, weights 0.8 and −0.4, bias −0.1. The neuron multiplies each input by its weight and adds the bias. The result, 0.7, is the weighted sum. The sigmoid converts it to approximately 0.668188. The squared error is approximately 0.110099.

Click **Step calculation** three times. First the forward pass displays the prediction and error. Next, backpropagation reveals how sensitive the loss is to each parameter. Finally, gradient descent adjusts the parameters. The second weight does not change in this example because its input is zero. The output is recalculated from the updated parameters, whilst the calculation inspector retains the trace of the update. Repeat to see the effect of learning.

To experiment manually, pause, change an input, weight, bias or learning rate, and select **Apply parameters / example**. Inspect the new prediction before training.

### 2. OR and XOR

| Input 1 | Input 2 | OR | XOR |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 1 |
| 1 | 0 | 1 | 1 |
| 1 | 1 | 1 | 0 |

OR means at least one input is 1; XOR means exactly one is 1. A single sigmoid neuron can classify OR because a straight line separates its two classes. XOR places the positive examples at opposite corners, making a single straight boundary insufficient. Training longer does not remove this architectural limitation.

Select Hidden-layer XOR to add two hidden neurons. Each can learn a different intermediate response; the output neuron combines their responses. With the reference initialisation and learning rate 0.1, the network correctly classifies all four examples after 5,000 epochs. Reference predictions in dataset order are approximately 0.070415, 0.936063, 0.942592 and 0.062388. Last epoch loss is approximately 0.004065. Other initialisations may fail to converge. This evaluates the training examples, not generalisation.

## Controls

| Control | Purpose |
| --- | --- |
| Demonstration | Select an architecture and dataset; resets to its reference defaults. |
| Learning rate | Positive scale for gradient descent adjustments; apply edits to start a new history. |
| Stop at epoch | Training limit (1–100,000); a previously completed limit can be increased. |
| Slow | Display forward, backward and update stages individually. |
| Normal | Four examples per batch. |
| Fast | Fifty examples per batch. |
| Run / Pause | Start or resume training, or stop it without losing the training cursor. |
| Step calculation | Reveal forward pass, then gradients, then commit the update. |
| Step example / Step epoch | Complete the next example or remaining examples in the current epoch. |
| Inspect example | Select a read-only example when no calculation is pending. |
| Apply / Discard | Start a new experiment using edited values, or restore the current values. |
| Reset experiment | Restore the last applied initial settings and clear history. |
| Restore defaults | Restore the selected demonstration's C++ reference settings. |

An epoch is one pass through the dataset (four examples for OR/XOR; one for Single neuron). Each example causes one parameter update. Speed does not change the learning algorithm.

## The three network views

**3D live animation:** node brightness shows activation, connection colour indicates weight sign and thickness indicates its magnitude (capped for readability). Forward pulses represent weighted contributions. Backward pulses represent derivatives of the final loss along connections, not separate target values. Green highlights a committed parameter change. Click a node or connection, or use the component selector, for precise values. The pulse motion is an explanatory convention, not a physical simulation.

**3D learning surface:** the two horizontal axes represent input values from 0 to 1. Height represents the current network prediction. Blue regions are nearer 1 and amber nearer 0. Green markers indicate predictions at actual training examples; blue/amber markers indicate targets. Compare the same experiment before and after training. Intermediate locations are model responses to inputs that may not have been in the training dataset. The morph between before and after states is graphical interpolation, not additional optimisation steps. This is not a loss landscape.

**2D static diagram:** the same weights and activations without animation. Rotate, tilt or zoom the 3D views with the camera controls, or drag the canvas. Reset view restores the default camera; it does not reset training. Reduced-motion preferences suppress animation. The numeric inspectors remain available.

## The charts and calculations

- **Current predictions:** a read-only evaluation at the current weights. Predictions at or above 0.5 classify as 1. Non-binary targets in Single neuron mode do not have a binary correctness result.
- **Input-space classification:** the current decision regions, with the actual training targets marked separately.
- **Learning history:** mean squared error encountered before each update during an epoch. Current mean loss evaluates all examples at the same current weights; the two measures differ.
- **Sigmoid:** the activation curve and its local tangent. A steep tangent indicates greater sensitivity to small changes in the weighted sum, and a flat tangent indicates smaller sensitivity.
- **Calculation inspector:** weighted sums, activations, derivatives and parameter changes. A dash means the value is not applicable or the stage has not been displayed.

## What is calculus doing here?

A derivative is a local rate of change. The chain rule combines rates of change along a sequence of calculations. Backpropagation calculates how the final loss responds to a small change in each parameter, including the hidden neurons. Gradient descent subtracts the learning rate multiplied by that derivative. Positive gradients suggest decreasing the parameter, negative gradients suggest increasing it. This is a local direction, not a guarantee that every step will improve every example. Very large steps can overshoot.

For the equations, expand **Optional mathematics** in the calculation inspector or read [ENGINE.md](ENGINE.md). The numerical engine and renderer details are in [VISUALISER.md](VISUALISER.md).

## Limitations

Only the four educational demonstrations are supported. The networks have fixed architecture; learning changes numerical parameters, not their topology. The examples do not demonstrate production AI, intelligence in general, or generalisation to unseen data. Technical correctness has been tested; educational effectiveness still requires learner feedback.
