import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from modules.stage1_corpus import build_and_save_corpus, analyze_georgian_challenges
from modules.stage2_fst_spell import GeorgianFST, HybridGeorgianSpellchecker, levenshtein_distance
from modules.stage3_ir_qa import CompositionalSemanticAnalyzer, HybridSearchEngine, TextRankSummarizer, MultiHopQAAndVerifier
from modules.stage4_fol_speech_mt import (
    GeorgianToFOLTranslator,
    GeorgianG2PAndTTS,
    AcousticAnalyzerAndASR,
    SemanticMachineTranslator,
    AUDIO_DIR,
)
from modules.stage5_metrics import run_full_evaluation


class TestGeorgianNLPPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus_path = os.path.join(BASE_DIR, "data", "corpus.json")
        cls.corpus = build_and_save_corpus(cls.corpus_path)
        cls.fst = GeorgianFST()
        cls.spell = HybridGeorgianSpellchecker(cls.corpus_path)
        cls.sem = CompositionalSemanticAnalyzer()
        cls.engine = HybridSearchEngine(cls.corpus_path)
        cls.summarizer = TextRankSummarizer(cls.engine)
        cls.qa = MultiHopQAAndVerifier(cls.engine)
        cls.fol = GeorgianToFOLTranslator()
        cls.g2p_tts = GeorgianG2PAndTTS()
        cls.asr = AcousticAnalyzerAndASR()
        cls.mt = SemanticMachineTranslator()

    # --- ეტაპი 1 ტესტები ---
    def test_stage1_corpus_size_and_genres(self):
        self.assertGreaterEqual(len(self.corpus), 100)
        genres = {item["genre"] for item in self.corpus}
        self.assertEqual(len(genres), 3)

    def test_stage1_four_georgian_challenges(self):
        challenges = analyze_georgian_challenges()
        self.assertEqual(len(challenges), 4)
        self.assertTrue(challenges["4_თავისუფალი_სიტყვათწყობა"]["როლები_ემთხვევა"])

    # --- ეტაპი 2 ტესტები ---
    def test_stage2_fst_analysis_and_synthesis(self):
        gen = self.fst.generate("სტუდენტ", "PL", "ERG")
        self.assertEqual(gen["word"], "სტუდენტებმა")
        ana = self.fst.analyze("სტუდენტებმა")
        self.assertEqual(ana["stem"], "სტუდენტ")
        self.assertEqual(ana["number"], "მრავლობითი")
        self.assertEqual(ana["case"], "მოთხრობითი")

    def test_stage2_hybrid_spellchecker_rules_and_levenshtein(self):
        self.assertGreaterEqual(len(self.spell.SYNTACTIC_RULES), 25)
        self.assertEqual(levenshtein_distance("კანოი", "კანონი"), 1)
        self.assertEqual(
            self.spell.correct_text("სტუდენტები ეზოში სწავლობს.")["corrected"],
            "სტუდენტები ეზოში სწავლობენ."
        )
        self.assertEqual(
            self.spell.correct_text("სტუდენტი რთული ამოცანა ამოხსნა.")["corrected"],
            "სტუდენტმა რთული ამოცანა ამოხსნა."
        )

    # --- ეტაპი 3 ტესტები ---
    def test_stage3_semantic_roles_and_homonyms(self):
        res = self.sem.analyze_sentence(self.sem.COMPLEX_SENTENCES[3])
        self.assertEqual(res["main_roles"]["აგენსი (Agent)"], "მებაღემ")
        self.assertIn("ბარით", res["main_roles"]["ინსტრუმენტი (Instrument)"])
        self.assertGreaterEqual(len(res["wsd_homonyms"]), 2)

    def test_stage3_ir_summarization_and_multihop_qa(self):
        summary = self.summarizer.summarize_genre("სამეცნიერო-იურიდიული", top_n=3)
        self.assertEqual(len(summary), 3)

        single = self.qa.answer_single_hop("რა არის საქართველოს უზენაესი კანონი?")
        self.assertEqual(single["doc_id"], 13)

        mhop = self.qa.answer_multi_hop("ვინ ესწრება იმ ღონისძიებას, რომელიც თბილისში დღეს გაიხსნა?")
        self.assertEqual(mhop["hop1_doc_id"], 36)
        self.assertEqual(mhop["hop2_doc_id"], 37)

        ver = self.qa.verify_logical_statement(
            "საქართველოს კონსტიტუცია უზენაესი კანონია და საჯარო რეესტრი უძრავი ქონების საკუთრებას არეგისტრირებს."
        )
        self.assertIn("TRUE", ver["truth_value"])

    # --- ეტაპი 4 ტესტები ---
    def test_stage4_fol_translation(self):
        res1 = self.fol.translate("ყველა სტუდენტი არის მკვლევარი.")
        self.assertEqual(res1["fol_formula"], "∀x (Student(x) → Researcher(x))")
        res2 = self.fol.translate("არცერთი კანონი არ არის უსამართლო.")
        self.assertEqual(res2["fol_formula"], "∀x (Law(x) → ¬Unfair(x))")

    def test_stage4_g2p_mfcc_and_mt(self):
        g2p = self.g2p_tts.grapheme_to_phoneme("კანონი")
        self.assertEqual(g2p["syllables"], "კა-ნო-ნი")

        wav_path = os.path.join(AUDIO_DIR, "test_kanoni.wav")
        self.g2p_tts.synthesize_wav("კანონი", wav_path)
        feat = self.asr.extract_mfcc(wav_path)
        self.assertEqual(len(feat["mean_mfcc_13"]), 13)

        en = self.mt.translate_ka_to_en("სტუდენტმა ამოცანა ამოხსნა.")
        self.assertEqual(en["translation"], "The student solved the problem.")
        ka = self.mt.translate_en_to_ka("The student solved the problem.")
        self.assertEqual(ka["translation"], "სტუდენტმა ამოცანა ამოხსნა.")

    # --- ეტაპი 5 ტესტები ---
    def test_stage5_metrics_report(self):
        report = run_full_evaluation()
        self.assertGreaterEqual(report["1_spellchecker_metrics"]["f1"], 0.9)
        self.assertEqual(report["2_qa_ie_metrics"]["exact_match"], 1.0)
        self.assertGreater(report["3_summarization_rouge"]["rouge_1_f1"], 0.5)
        self.assertGreater(report["4_translation_bleu_chrf"]["KA_to_EN_BLEU"], 0.8)


if __name__ == "__main__":
    unittest.main(verbosity=2)