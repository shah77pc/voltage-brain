"""
Brain Voltage Simulator: How neurons use voltage to produce and predict words.

Simulates leaky integrate-and-fire (LIF) neurons with realistic membrane
voltage dynamics. Words are encoded as spike patterns, and the network
learns to predict the next word by adjusting synaptic weights (STDP-like learning).
"""

import numpy as np
import random

# ── Neuron Model ──────────────────────────────────────────────────────

class LIFNeuron:
    """Leaky Integrate-and-Fire neuron with realistic voltage dynamics."""

    def __init__(self, name="neuron"):
        self.name = name
        self.v = -70.0        # membrane potential (mV), resting
        self.v_rest = -70.0   # resting potential
        self.v_thresh = -55.0 # threshold for firing
        self.v_peak = 40.0    # peak of action potential (spike)
        self.v_reset = -75.0  # after-spike reset (hyperpolarization)
        self.tau = 20.0       # membrane time constant (ms)
        self.refractory = 0   # refractory period counter
        self.spike_history = []
        self.voltage_history = []

    def step(self, input_current, dt=1.0):
        """Advance one timestep. Returns True if neuron fires."""
        self.voltage_history.append(self.v)

        if self.refractory > 0:
            self.refractory -= dt
            self.v = self.v_reset
            self.spike_history.append(False)
            return False

        # Leaky integration: dV/dt = (-(V - V_rest) + I) / tau
        dv = (-(self.v - self.v_rest) + input_current) / self.tau * dt
        self.v += dv

        if self.v >= self.v_thresh:
            self.v = self.v_peak  # action potential!
            self.spike_history.append(True)
            self.refractory = 5.0  # 5ms refractory
            # next step will reset
            return True

        self.spike_history.append(False)
        return False

    def reset(self):
        if self.v == self.v_peak:
            self.v = self.v_reset


# ── Word-to-Spike Encoding ───────────────────────────────────────────

class BrainVocabulary:
    """Maps words to groups of neurons (cell assemblies), like the brain does."""

    def __init__(self, words):
        self.words = list(set(words))
        self.word_to_idx = {w: i for i, w in enumerate(self.words)}
        self.n_words = len(self.words)
        self.neurons_per_word = 5  # each word = a small assembly

        # Create neuron assemblies
        self.assemblies = {}
        for word in self.words:
            self.assemblies[word] = [
                LIFNeuron(f"{word}_{i}") for i in range(self.neurons_per_word)
            ]

        # Each word has a unique spike-rate pattern
        rng = np.random.RandomState(42)
        self.word_patterns = {}
        for word in self.words:
            self.word_patterns[word] = rng.uniform(200, 500, self.neurons_per_word)

    def activate_word(self, word, steps=20, dt=1.0):
        """Inject current into a word's assembly, producing spikes."""
        if word not in self.assemblies:
            return None

        neurons = self.assemblies[word]
        pattern = self.word_patterns[word]
        spikes_over_time = []

        for t in range(steps):
            step_spikes = []
            for i, neuron in enumerate(neurons):
                neuron.reset()
                fired = neuron.step(pattern[i], dt)
                step_spikes.append(fired)
            spikes_over_time.append(step_spikes)

        return neurons, spikes_over_time


# ── Prediction Network ───────────────────────────────────────────────

class PredictionLayer:
    """
    Synaptic connections between word assemblies.
    Learns which word follows which (like the brain's predictive coding).
    Weights are adjusted by spike-timing: if word B fires after word A,
    the A→B synapse strengthens (Hebbian / STDP-like learning).
    """

    def __init__(self, vocab: BrainVocabulary):
        self.vocab = vocab
        n = vocab.n_words
        # Synaptic weight matrix: how strongly word_i predicts word_j
        self.weights = np.zeros((n, n))
        self.learning_rate = 0.3
        self.decay = 0.95

    def learn_sequence(self, words):
        """Learn word-to-word transitions from a sentence."""
        for i in range(len(words) - 1):
            w1, w2 = words[i], words[i + 1]
            if w1 in self.vocab.word_to_idx and w2 in self.vocab.word_to_idx:
                idx1 = self.vocab.word_to_idx[w1]
                idx2 = self.vocab.word_to_idx[w2]
                # Strengthen synapse (Hebbian: "neurons that fire together wire together")
                self.weights[idx1, idx2] += self.learning_rate
                # Decay competing connections
                self.weights[idx1] *= self.decay
                self.weights[idx1, idx2] /= self.decay  # undo decay for winner

    def predict_next(self, word):
        """Given a word, predict the next word using synaptic weights."""
        if word not in self.vocab.word_to_idx:
            return None, {}

        idx = self.vocab.word_to_idx[word]
        scores = self.weights[idx]

        if scores.sum() == 0:
            return None, {}

        # Softmax-like: convert synaptic strengths to probabilities
        exp_scores = np.exp(scores - scores.max())
        probs = exp_scores / exp_scores.sum()

        predictions = {self.vocab.words[i]: probs[i]
                       for i in range(len(probs)) if probs[i] > 0.01}
        best = self.vocab.words[np.argmax(probs)]
        return best, predictions


# ── Visualization ─────────────────────────────────────────────────────

def show_voltage_trace(neurons, word, width=60):
    """ASCII plot of membrane voltage over time for a word's neurons."""
    print(f"\n{'═' * (width + 20)}")
    print(f"  ⚡ VOLTAGE TRACE: \"{word}\"")
    print(f"{'═' * (width + 20)}")

    v_min, v_max = -80, 45

    for neuron in neurons[:3]:  # show first 3 neurons
        trace = neuron.voltage_history[-20:] if len(neuron.voltage_history) >= 20 else neuron.voltage_history
        print(f"\n  {neuron.name}:")
        print(f"  {'─' * width}  +40mV (spike)")

        line = "  "
        for v in trace:
            pos = int((v - v_min) / (v_max - v_min) * (width - 1))
            pos = max(0, min(width - 1, pos))
            line += "█" if v > -55 else "▓" if v > -65 else "░"
        print(f"  {line}")

        # Show voltage values
        vals = " ".join(f"{v:+.0f}" for v in trace[-8:])
        print(f"  last 8 steps (mV): {vals}")
        print(f"  {'─' * width}  -75mV (reset)")

        spike_count = sum(neuron.spike_history[-20:])
        print(f"  spikes: {spike_count}  |  final voltage: {neuron.voltage_history[-1]:.1f} mV")


def show_spike_raster(spikes_over_time, word, n_neurons=5):
    """Show spike raster: time vs neuron."""
    print(f"\n  SPIKE RASTER: \"{word}\"")
    print(f"  time ──►")
    for i in range(n_neurons):
        row = f"  n{i} │"
        for t_spikes in spikes_over_time:
            row += "│" if t_spikes[i] else "·"
        print(row)
    print()


def show_prediction(predictor, word, top_n=5):
    """Display prediction results with bar chart."""
    best, probs = predictor.predict_next(word)
    if not best:
        print(f"  No predictions for \"{word}\"")
        return

    sorted_preds = sorted(probs.items(), key=lambda x: -x[1])[:top_n]
    max_prob = sorted_preds[0][1]

    print(f"\n  🧠 After \"{word}\", the brain predicts:")
    print(f"  {'─' * 45}")
    for w, p in sorted_preds:
        bar_len = int(p / max_prob * 25)
        marker = " ◄── WINNER" if w == best else ""
        print(f"  {w:>12s} │{'█' * bar_len} {p:.1%}{marker}")
    print()


# ── Main Simulation ──────────────────────────────────────────────────

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║         BRAIN VOLTAGE SIMULATOR: WORD PREDICTION            ║
    ║                                                              ║
    ║  How neurons use electrical voltage to produce & predict     ║
    ║  words — just like your brain does right now reading this.   ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

    # ── Step 1: Training sentences ──
    sentences = [
        "the cat sat on the mat",
        "the dog sat on the rug",
        "the cat chased the dog",
        "the dog chased the cat",
        "the cat sat on the rug",
        "a dog sat on a mat",
        "the cat is on the mat",
        "a cat chased a dog",
        "the dog is on the rug",
        "the cat is a cat",
    ]

    all_words = []
    for s in sentences:
        all_words.extend(s.split())

    vocab = BrainVocabulary(list(set(all_words)))
    predictor = PredictionLayer(vocab)

    # ── Step 2: Learning phase ──
    print("  PHASE 1: LEARNING (strengthening synapses)")
    print("  ─────────────────────────────────────────────")
    for epoch in range(5):
        for sentence in sentences:
            words = sentence.split()
            predictor.learn_sequence(words)
        print(f"  epoch {epoch + 1}/5 — synapses updated across {len(sentences)} sentences")

    # ── Step 3: Activate words and show voltage ──
    print("\n  PHASE 2: WORD ACTIVATION (voltage dynamics)")
    print("  ─────────────────────────────────────────────")
    print("  When you read a word, neurons in its assembly depolarize.")
    print("  If voltage crosses -55mV → ACTION POTENTIAL (spike)!")

    test_words = ["the", "cat", "sat"]
    for word in test_words:
        result = vocab.activate_word(word, steps=20)
        if result:
            neurons, spikes = result
            show_voltage_trace(neurons, word)
            show_spike_raster(spikes, word)

    # ── Step 4: Predictions ──
    print("\n  PHASE 3: PREDICTION (synaptic voting)")
    print("  ─────────────────────────────────────────────")
    print("  Each word's spikes propagate through synapses.")
    print("  The next word's assembly with strongest input wins.\n")

    for word in ["the", "cat", "sat", "on", "dog", "chased"]:
        show_prediction(predictor, word)

    # ── Step 5: Generate a sentence ──
    print("\n  PHASE 4: SENTENCE GENERATION")
    print("  ─────────────────────────────────────────────")
    print("  The brain generates speech by chaining predictions:\n")

    start = "the"
    generated = [start]
    current = start
    for _ in range(7):
        best, _ = predictor.predict_next(current)
        if not best or best in generated[-2:]:  # avoid tight loops
            candidates = [w for w in vocab.words if w not in generated[-2:]]
            best = random.choice(candidates) if candidates else None
        if not best:
            break
        generated.append(best)
        current = best

    sentence = " ".join(generated)
    print(f"  Generated: \"{sentence}\"")

    # Show voltage of the generated sequence
    print("\n  Voltage cascade during generation:")
    for word in generated[:4]:
        result = vocab.activate_word(word, steps=10)
        if result:
            neurons, _ = result
            avg_v = np.mean([n.voltage_history[-1] for n in neurons])
            spikes = sum(any(s) for s in zip(*[n.spike_history[-10:] for n in neurons]))
            bar = "█" * int((avg_v + 75) / 2)
            print(f"    \"{word:>8s}\" → avg voltage: {avg_v:+.1f}mV  spikes: {spikes}  {bar}")

    print(f"\n{'═' * 65}")
    print("  KEY INSIGHT: The brain predicts words by voltage competition.")
    print("  Neurons fire → spikes travel synapses → next word's assembly")
    print("  gets excited → strongest assembly wins → you 'think' that word.")
    print(f"{'═' * 65}\n")


if __name__ == "__main__":
    main()
