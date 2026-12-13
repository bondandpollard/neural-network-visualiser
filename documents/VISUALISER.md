# Interactive visualiser — v1.0.0

11 December 2026

## Installation

**[Run How Neural Networks Learn online](https://bondandpollard.github.io/neural-network-visualiser/).**

Clone or download the complete repository and open `index.html` in a modern browser. Keep the original directory structure intact. No external runtime libraries or services are used. The mathematical engine and its 27 regression tests remain unchanged since Stage 1. See [USER_GUIDE.md](USER_GUIDE.md) for local operation and the introductory experiments.

## Training controls

- Select one of four demonstrations. Switching modes restores the C++ reference parameters.
- Run training to the chosen epoch limit, or pause and resume. Slow mode displays the forward, backward and update phases in sequence (approximately 760 ms between phases). Normal and Fast modes execute batches of 4 and 50 examples respectively, displaying sampled completed states rather than replaying every calculation. Speed does not change the learning rate or training order.
- Step calculation reveals the forward pass, then the gradients, then commits one example. No parameters are committed until the third step. The complete trace is calculated in advance for staged display; the engine commits an example once only. Pausing Slow mode may leave a pending calculation, which is resumed without committing it twice. Pause also freezes an active 3D animation.
- Step example completes the next example (including a pending calculation); Step epoch completes the current epoch, including any previously processed examples.
- Select an example for read-only inspection; selection does not change the training order.
- Edit parameters, single-neuron example or learning rate while paused. Apply starts a new experiment and history at the edited values, discarding any pending trace. Discard restores the current values without changing training state. Reset restores the last applied initial values. Restore defaults restores the reference values.
- Soft targets are permitted in single-neuron mode; classification correctness is not applicable to non-binary targets.

## 3D network

The default view is a perspective projection of fixed three-dimensional node coordinates, rendered on HTML Canvas using its 2D drawing context. It is not a WebGL mesh renderer. Drag the scene to rotate the camera, or use the accessible rotate, tilt and zoom buttons. Reset view restores the initial camera. Rotation and zoom are bounded for usability; extreme angles or zoom can obscure labels, in which case reset the camera or use the component inspector. No camera interaction affects learning. The 2D view retains the Stage 2 SVG representation.

| Visual feature | Meaning |
| --- | --- |
| Node label and glow | Current input value or sigmoid activation |
| Blue / amber / neutral edge | Positive / negative / zero committed weight |
| Edge thickness | Absolute weight magnitude (capped at 8, scaled to viewport) |
| Forward pulse | Actual source activation multiplied by the corresponding weight; positive blue, negative amber |
| Backward pulse | Destination dL/dz multiplied by the **pre-update** weight; positive violet, negative amber |
| Pulse size | Bounded scale of absolute contribution or derivative magnitude; zero produces no pulse |
| Green highlight | A nonzero parameter change from the committed gradient descent step |
| Edge-width interpolation | Visual transition between pre-update and committed weight magnitudes; labels remain the actual committed values |
| Bias label / green ring | Current bias / nonzero committed bias update |
| Grid | Spatial reference only, not a loss landscape |

Pulse movement is an explanatory sequencing convention, not physical signal travel. In the two-layer network, forward pulses traverse input-to-hidden connections before hidden-to-output connections; backward pulses traverse these layers in reverse. A backward pulse represents an edge's contribution to the derivative of the final loss with respect to the source activation, not the gradient with respect to that edge's weight. Input nodes themselves are not trainable. A hidden neuron receives no separate target or loss.

Click a neuron or connection, or select it using the component selector below the scene, to examine actual activations, weights, bias, gradients and updates. The detailed inspector uses nine significant digits; scene labels are rounded for readability. The original calculation inspector retains pre-update values. The main network and prediction table use the current committed parameters, including after an update. A dash denotes an unavailable or not-yet-revealed quantity.

Animations last approximately 620 ms per phase in manual stepping and Slow mode. Normal and Fast training sample completed states. The browser's `prefers-reduced-motion` preference suppresses the animated transition without changing the mathematical calculations. Manual steps, numeric inspection and the static 2D view remain available.


## Learning surface

A second three-dimensional view now shows the current prediction surface across the whole input square. The horizontal axes are Input 1 and Input 2; the vertical axis is the network prediction. This is not a loss landscape and it does not visualise hidden weights directly. Instead it shows the function currently implemented by the network.

| Visual feature | Meaning |
| --- | --- |
| Surface height | Current prediction for the corresponding input pair |
| Blue surface tint | Prediction near 1 |
| Amber surface tint | Prediction near 0 |
| Green post | Current prediction at an actual training example |
| Blue / amber post | Target value at that training example |
| Morph animation during an update | Transition from the pre-update surface to the committed post-update surface |

The default projection scale is 450; camera yaw is −0.55, pitch is −0.28, zoom is 1 and the vertical position is 0.72 of the canvas height. Intermediate morph frames interpolate predictions between real endpoints, not additional training states. In Hidden-layer XOR mode this makes the emergence of the non-linear solution visible. The surface can be rotated, tilted and zoomed using the same controls as the network view. The browser's `prefers-reduced-motion` preference disables the morph animation without changing any calculations.

## Supporting charts

The decision chart samples the current model at the centres of a 32 × 32 grid; training targets are separately drawn as labelled markers. The sigmoid curve includes the local tangent; the loss chart uses actual pre-update epoch means, with a min/max envelope when the history exceeds plot resolution. All charts are rendered locally.

## Verification

From the repository root:

```bash
node --test test/neural-network.test.js test/network-3d.test.js test/learning-surface.test.js
```

All 40 tests passed (27 existing mathematical tests, 7 Stage 3 renderer-mapping tests and 6 new learning-surface tests). The new tests verify full-grid sampling, exact corner predictions, interpolation between pre-update and post-update surfaces, example-marker prediction morphing, projection stability and non-mutation of parameters or traces.

The optional browser regression script requires Python Playwright and Chromium (test-only dependencies):

```bash
python -m pip install playwright
python -m playwright install chromium
python test/visualiser-browser.test.py
```

Set `CHROMIUM_PATH` to use a locally installed Chromium executable. All 15 browser check groups passed, including the seven contextual educational panels, the 50-example speed label, camera rotation by buttons and dragging, the new learning-surface view, zoom and reset, component selection, 2D fallback, changing animation frames, staged commits, parameter editing, OR, single-neuron XOR, pause/resume during a pending calculation, 5,000-epoch hidden XOR, mobile width, reduced motion and absence of browser exceptions. The hidden XOR run still displayed predictions 0.070415, 0.936063, 0.942592 and 0.062388 with last mean training loss 0.004065.

The browser test injects the exact HTML, CSS and JavaScript files in declared order into a real Chromium page. It exercises controls and rendering but does not test local-file or hosted URL resolution. The developer has manually accepted the application in their browser. GitHub Pages is now enabled; independent verification of the hosted application remains to be confirmed.

## Release status

The introductory instructions, seven contextual educational panels and [USER_GUIDE.md](USER_GUIDE.md) complete the agreed application scope. Version 1.0.0 has been accepted for release. The repository is public, GitHub Pages is enabled and the project is released under the [MIT Licence](../LICENSE). Website integration and hosted application acceptance remain to be confirmed. A parameter-space loss landscape remains outside the agreed version 1 scope. Independent learner feedback is desirable; technical testing alone does not establish educational effectiveness. No website or reference C++ files were modified during development of the visualiser.
