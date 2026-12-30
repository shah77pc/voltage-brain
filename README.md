# Voltage Brain

I built this small Python experiment to explore how a simplified leaky integrate-and-fire neuron responds to an input, and how synthetic word assemblies can be connected to a toy next-word predictor.

There are two distinct pieces: a membrane-voltage simulator with threshold, peak, reset, and refractory state; and a transition-weight matrix trained on adjacent tokens in a few built-in, synthetic sentences. The latter is Hebbian-inspired and uses weight strengthening and decay, but it is not a measured spike-timing-dependent plasticity rule, a biological model of language production, or a modern language model. `PredictionLayer.learn_sequence` updates the matrix from adjacent token indices only; it does not receive simulated spike times or voltage traces. The toy predictor and the simulated word assemblies are therefore not a spike-driven learning system. This project is illustrative, not clinical or neuroscientific validation.

## Computed voltage trace

![Actual simulated voltage and spikes](docs/voltage-trace.png)

[SVG version](docs/voltage-trace.svg).

I generated the diagram from the original neuron class using 80 one-millisecond steps and a synthetic input schedule. It displays post-step model voltage, input, and seven observed simulated spike events. The [CSV trace](docs/voltage-trace.csv) contains 80 samples at step labels 0–79 ms, with membrane voltage in mV. The [JSON summary](docs/trace-summary.json) records seven spike step labels (10, 17, 24, 31, 38, 48 and 58 ms) and the synthetic input schedule. The input values are model inputs, not calibrated or measured physical current. These are computed model outputs, not a biological recording.

## Run

Python 3.11 or later and NumPy.

```sh
python -m pip install -r requirements.txt
python voltage_brain.py
```

The original script prints synthetic voltage traces, spike rasters and toy next-token predictions. It uses small built-in sentences, not a downloaded corpus, and it can run offline. Some vocabulary ordering and generation behavior can vary between runs.

## Tests

```sh
python -B -m unittest -v test_voltage_brain
```

The dependency-free tests execute the exact original LIFNeuron definition extracted through Python's AST to test resting voltage, threshold firing, reset and refractory behavior. With NumPy installed, the integration tests import the original full module and additionally exercise synthetic cell-assembly activation and transition learning. These are behavioral smoke checks, not evidence of predictive accuracy or biological realism.

In the recorded December 30, 2026 validation, I ran the complete suite on Python 3.12.13 with NumPy 2.3.5 in an isolated environment: all six tests passed (four dependency-free neuron checks and two full-module integration tests). I also executed the original synthetic demo end to end without errors, and a direct import of the full module reproduced all 80 recorded voltage samples and seven spike events exactly. These are historical, limited implementation and execution checks, not an ongoing CI result or evidence of language prediction accuracy or biological validity.
