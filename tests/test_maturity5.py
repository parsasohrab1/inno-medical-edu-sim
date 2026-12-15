import json
import unittest

from inno_medical_edu_sim import vignette_eval
from inno_medical_edu_sim.public_data import load_medqa, load_pubmedqa


class TestMaturity5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_medqa("train")
        cls.test = load_medqa("test")
        cls.pq = load_pubmedqa("test")

    def test_medqa_shapes(self):
        self.assertGreaterEqual(len(self.train), 10000)
        self.assertEqual(len(self.test), 1273)
        self.assertIn("concepts", self.test[0])
        self.assertTrue(self.test[0]["answer_idx"])

    def test_scoring_perfect_on_gold(self):
        sample = self.test[:50]
        rep = vignette_eval.evaluate_scoring(sample)
        self.assertEqual(rep["letter_accuracy"], 1.0)
        self.assertEqual(rep["text_accuracy"], 1.0)

    def test_pubmedqa_scoring(self):
        rep = vignette_eval.evaluate_scoring(self.pq[:20], vignette_eval.score_pubmedqa)
        self.assertEqual(rep["letter_accuracy"], 1.0)

    def test_retrieval_beats_or_matches_random_on_sample(self):
        bank = self.train[:800]
        queries = self.test[:40]
        idx = vignette_eval.FeedbackIndex(bank, seed=0)
        rep = vignette_eval.evaluate_retrieval(idx, queries, k=5, seed=1)
        self.assertGreaterEqual(rep["tfidf_mean_concept_jaccard"], rep["random_mean_concept_jaccard"] - 1e-9)

    def test_run_maturity5_writes_results(self):
        rep = vignette_eval.run_maturity5(seed=0, write_figures=True)
        self.assertEqual(rep["maturity_level"], 5)
        self.assertEqual(rep["scoring_medqa_test"]["letter_accuracy"], 1.0)
        self.assertGreater(rep["feedback_retrieval_medqa_test"]["tfidf_mean_concept_jaccard"], 0.0)
        with open("docs/results.json", encoding="utf-8") as f:
            disk = json.load(f)
        self.assertEqual(disk["scoring_medqa_test"]["letter_accuracy"], rep["scoring_medqa_test"]["letter_accuracy"])


if __name__ == "__main__":
    unittest.main()
