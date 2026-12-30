# Voltage Brain

Two small mechanisms share this demo. A leaky integrate-and-fire neuron turns synthetic input into a voltage trace and spikes. Separately, a word-transition table learns which token follows which in ten built-in sentences. The transition learner reads token indices; it does not read the neuron's voltage or spike times.

## Follow the voltage

![Simulated membrane voltage, synthetic input, and spike events across 80 one-millisecond steps](docs/voltage-trace.svg)

[PNG figure](docs/voltage-trace.png) · [80-row trace CSV](docs/voltage-trace.csv) · [Input schedule and spike-step summary](docs/trace-summary.json)

The recorded run starts at −70 mV. Its input is 0 for steps 0–9, 300 for 10–39, 100 for 40–64, and 0 for 65–79. These are arbitrary synthetic model units, not calibrated electrical current. The x-axis uses simulation step labels, 0–79 ms; the plotted voltage is the **post-step** state.

The neuron integrates input while leaking toward its −70 mV rest value, with a 20 ms membrane time constant. Crossing −55 mV sets the displayed voltage to a +40 mV spike peak. A spike is followed by a five-millisecond refractory counter and a −75 mV reset. In this trace, spikes occur at steps **10, 17, 24, 31, 38, 48, and 58 ms**. The plotted input and spike raster are aligned with those same step labels.

## What the word demo learns

`BrainVocabulary` creates five `LIFNeuron` instances per word and assigns each word a fixed synthetic input pattern. Activating a word produces voltage and spike histories for its assembly.

`PredictionLayer.learn_sequence` takes adjacent words from the built-in sentences. It increases the corresponding transition weight and decays competing weights in that source word's row. `predict_next` normalizes a row of weights into scores and selects its highest-scoring word. This is a toy adjacent-token predictor, independent of the voltage simulation; the repository reports no next-word accuracy evaluation.

## Run it

Python 3.11 or later and NumPy are required.

```sh
python -m pip install -r requirements.txt
python voltage_brain.py
```

The script prints synthetic voltage traces, spike rasters, next-token scores, and a generated sentence. It uses only built-in sentences and runs offline. Vocabulary ordering and generation can vary between runs.

## Verify the behavior

```sh
python -B -m unittest -v test_voltage_brain
```

The dependency-free tests extract the original `LIFNeuron` definition through Python's AST and check rest, threshold firing, reset, and refractory behavior. With NumPy installed, integration tests import the full module and check assembly activation and transition learning.

The recorded December 30, 2026 validation used Python 3.12.13 and NumPy 2.3.5: all six tests passed, the synthetic demo ran end to end, and a direct module import reproduced the 80 trace samples and seven spike events.
