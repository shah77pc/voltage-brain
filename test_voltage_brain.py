import ast
import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).with_name("voltage_brain.py")


def load_neuron_class():
    # The class itself depends only on Python; extract it unchanged so
    # membrane-dynamics checks remain runnable without NumPy.
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LIFNeuron"
    )
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["LIFNeuron"]


class NeuronTests(unittest.TestCase):
    def setUp(self):
        self.neuron = load_neuron_class()()

    def test_resting_voltage(self):
        self.assertFalse(self.neuron.step(0))
        self.assertEqual(self.neuron.v, -70)

    def test_threshold_spike(self):
        self.assertTrue(self.neuron.step(300))
        self.assertEqual(self.neuron.v, 40)

    def test_reset_after_spike(self):
        self.neuron.step(300)
        self.neuron.reset()
        self.assertEqual(self.neuron.v, -75)

    def test_refractory_and_refiring(self):
        self.neuron.step(300)
        self.neuron.reset()
        self.assertTrue(all(not self.neuron.step(300) for _ in range(5)))
        self.assertEqual(self.neuron.refractory, 0)
        self.assertFalse(self.neuron.step(300))
        self.assertTrue(self.neuron.step(300))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
class FullModuleTests(unittest.TestCase):
    def test_word_assembly_shape_and_spikes(self):
        from voltage_brain import BrainVocabulary

        vocabulary = BrainVocabulary(["one", "two"])
        neurons, raster = vocabulary.activate_word("one", steps=20)
        self.assertEqual(len(neurons), 5)
        self.assertEqual(len(raster), 20)
        self.assertTrue(all(len(row) == 5 for row in raster))
        self.assertTrue(any(any(row) for row in raster))

    def test_learning_prefers_seen_transition(self):
        from voltage_brain import BrainVocabulary, PredictionLayer

        model = PredictionLayer(BrainVocabulary(["one", "two", "three"]))
        for _ in range(5):
            model.learn_sequence(["one", "two"])
        best, probs = model.predict_next("one")
        self.assertEqual(best, "two")
        self.assertGreater(probs["two"], probs["three"])


if __name__ == "__main__":
    unittest.main()
