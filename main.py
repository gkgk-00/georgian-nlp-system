import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from modules.stage1_corpus import build_and_save_corpus, analyze_georgian_challenges, print_corpus_statistics
from modules.stage2_fst_spell import GeorgianFST, HybridGeorgianSpellchecker
from modules.stage3_ir_qa import CompositionalSemanticAnalyzer, HybridSearchEngine, TextRankSummarizer, MultiHopQAAndVerifier
from modules.stage4_fol_speech_mt import GeorgianToFOLTranslator, GeorgianG2PAndTTS, SemanticMachineTranslator
from modules.stage5_metrics import run_full_evaluation


def run_end_to_end_pipeline():
    """უშვებს სრულ 5-ეტაპიან ინტეგრირებულ NLP კონვეიერს (ვარიანტი A)."""
    print("=" * 72)
    print("ქართული ენის ინტეგრირებული NLP სისტემა (End-to-End Pipeline — ვარიანტი A)")
    print("=" * 72)

    # ეტაპი 1: კორპუსის აგება
    corpus_path = os.path.join(BASE_DIR, "data", "corpus.json")
    corpus = build_and_save_corpus(corpus_path)
    print_corpus_statistics(corpus)
    challenges = analyze_georgian_challenges()
    print(f"\n[ეტაპი 1] გაანალიზდა ქართული ენის {len(challenges)} სპეციფიკური სირთულე.")

    # ეტაპი 2: FST და მართლმწერი
    fst = GeorgianFST()
    spell = HybridGeorgianSpellchecker(corpus_path)
    sample_err = "მოსამართლე მნიშვნელოვანი გადაწყვეტილება მიიღო."
    spell_res = spell.correct_text(sample_err)
    fst_res = fst.analyze("სტუდენტებმა")
    print(f"\n[ეტაპი 2] FST ანალიზი: 'სტუდენტებმა' -> ფუძე='{fst_res['stem']}', აფიქსი=[{fst_res['affixes']}], {fst_res['case']}")
    print(f"[ეტაპი 2] მართლმწერი: '{sample_err}' -> '{spell_res['corrected']}'")

    # ეტაპი 3: სემანტიკა, ძიება, რეზიუმე და Multi-Hop QA
    sem = CompositionalSemanticAnalyzer()
    engine = HybridSearchEngine(corpus_path)
    summarizer = TextRankSummarizer(engine)
    qa = MultiHopQAAndVerifier(engine)

    sem_res = sem.analyze_sentence(sem.COMPLEX_SENTENCES[2])
    summary = summarizer.summarize_genre("სამეცნიერო-იურიდიული", top_n=2)
    mhop = qa.answer_multi_hop("ვინ ესწრება იმ ღონისძიებას, რომელიც თბილისში დღეს გაიხსნა?")
    print(f"\n[ეტაპი 3] სემანტიკური ფორმულა: {sem_res['predicate_argument_structure']}")
    print(f"[ეტაპი 3] TextRank ტოპ-1 რეზიუმე: {summary[0]['sentence']}")
    print(f"[ეტაპი 3] Multi-Hop QA პასუხი: {mhop['answer']}")

    # ეტაპი 4: FOL, G2P და MT
    fol = GeorgianToFOLTranslator()
    g2p = GeorgianG2PAndTTS()
    mt = SemanticMachineTranslator()
    fol_res = fol.translate("ყველა სტუდენტი არის მკვლევარი.")
    g2p_res = g2p.grapheme_to_phoneme("კონსტიტუცია")
    mt_res = mt.translate_ka_to_en("მოსამართლემ გადაწყვეტილება მიიღო.")
    print(f"\n[ეტაპი 4] FOL: {fol_res['fol_formula']}")
    print(f"[ეტაპი 4] G2P ('კონსტიტუცია'): {g2p_res['ipa']} | მარცვლები: {g2p_res['syllables']}")
    print(f"[ეტაპი 4] MT (KA->EN): {mt_res['translation']}")

    # ეტაპი 5: რაოდენობრივი შეფასება
    report = run_full_evaluation()
    print("\n[ეტაპი 5] საბოლოო მეტრიკები:")
    print(f"  - მართლმწერი F1: {report['1_spellchecker_metrics']['f1']}")
    print(f"  - QA Exact Match: {report['2_qa_ie_metrics']['exact_match']}")
    print(f"  - რეზიუმე ROUGE-1 / ROUGE-L: {report['3_summarization_rouge']['rouge_1_f1']} / {report['3_summarization_rouge']['rouge_l_f1']}")
    print(f"  - თარგმანი BLEU / chrF (KA->EN): {report['4_translation_bleu_chrf']['KA_to_EN_BLEU']} / {report['4_translation_bleu_chrf']['KA_to_EN_chrF']}")
    print(f"  - ASR WER / CER: {report['5_speech_asr_wer_cer']['WER']} / {report['5_speech_asr_wer_cer']['CER']}")
    print("=" * 72)


# ==============================================================================
# მსუბუქი REST API ინტერფეისი (სუფთა Python — http.server, გარე ბიბლიოთეკების გარეშე)
# გაშვება: python main.py --api
# ==============================================================================
def start_rest_api(host: str = "127.0.0.1", port: int = 8000):
    corpus_path = os.path.join(BASE_DIR, "data", "corpus.json")
    if not os.path.exists(corpus_path):
        build_and_save_corpus(corpus_path)

    fst = GeorgianFST()
    spell = HybridGeorgianSpellchecker(corpus_path)
    engine = HybridSearchEngine(corpus_path)
    summarizer = TextRankSummarizer(engine)
    qa = MultiHopQAAndVerifier(engine)
    fol = GeorgianToFOLTranslator()
    g2p = GeorgianG2PAndTTS()
    mt = SemanticMachineTranslator()

    class NLPRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, data: dict, status: int = 200):
            payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self._send_json({
                    "service": "Georgian End-to-End NLP System REST API (Variant A)",
                    "endpoints": {
                        "GET /": "სერვისის ინფორმაცია",
                        "GET /summary": "სამეცნიერო-იურიდიული კორპუსის TextRank რეზიუმე",
                        "GET /metrics": "სრული 5-ეტაპიანი შეფასების მეტრიკები",
                        "POST /spellcheck": '{"text": "ბავშვები ეზოში თამაშობს."}',
                        "POST /fst": '{"word": "სტუდენტებმა"}',
                        "POST /qa": '{"question": "რა არის საქართველოს უზენაესი კანონი?", "multi_hop": false}',
                        "POST /fol": '{"sentence": "ყველა სტუდენტი არის მკვლევარი."}',
                        "POST /translate": '{"sentence": "სტუდენტმა ამოცანა ამოხსნა.", "direction": "ka-en"}',
                        "POST /g2p": '{"text": "საქართველო"}',
                    }
                })
            elif self.path == "/summary":
                self._send_json({"summary": summarizer.summarize_genre("სამეცნიერო-იურიდიული", top_n=3)})
            elif self.path == "/metrics":
                self._send_json(run_full_evaluation())
            else:
                self._send_json({"error": "Endpoint not found"}, status=404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if self.path == "/spellcheck":
                self._send_json(spell.correct_text(body.get("text", "")))
            elif self.path == "/fst":
                self._send_json(fst.analyze(body.get("word", "")))
            elif self.path == "/qa":
                q = body.get("question", "")
                res = qa.answer_multi_hop(q) if body.get("multi_hop") else qa.answer_single_hop(q)
                self._send_json(res)
            elif self.path == "/fol":
                self._send_json(fol.translate(body.get("sentence", "")))
            elif self.path == "/translate":
                s = body.get("sentence", "")
                direction = body.get("direction", "ka-en")
                res = mt.translate_en_to_ka(s) if direction == "en-ka" else mt.translate_ka_to_en(s)
                self._send_json(res)
            elif self.path == "/g2p":
                self._send_json(g2p.grapheme_to_phoneme(body.get("text", "")))
            else:
                self._send_json({"error": "Endpoint not found"}, status=404)

    server = HTTPServer((host, port), NLPRequestHandler)
    print(f"REST API გაეშვა მისამართზე: http://{host}:{port}")
    print("შეგიძლიათ გახსნათ ბრაუზერში http://127.0.0.1:8000/ ან http://127.0.0.1:8000/metrics")
    print("გასაჩერებლად დააჭირეთ Ctrl + C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nREST API გაჩერდა.")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Georgian End-to-End NLP System")
    parser.add_argument("--api", action="store_true", help="გაუშვებს REST API სერვერს პორტზე 8000")
    args = parser.parse_args()

    if args.api:
        start_rest_api()
    else:
        run_end_to_end_pipeline()