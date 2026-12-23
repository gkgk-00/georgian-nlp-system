import json
import math
import os
import re
import sys
from collections import Counter

# Windows-ის ტერმინალში ქართული ასოების სწორად გამოსატანად
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from modules.stage2_fst_spell import HybridGeorgianSpellchecker, levenshtein_distance
from modules.stage3_ir_qa import HybridSearchEngine, TextRankSummarizer, MultiHopQAAndVerifier
from modules.stage4_fol_speech_mt import (
    GeorgianG2PAndTTS,
    AcousticAnalyzerAndASR,
    SemanticMachineTranslator,
    AUDIO_DIR,
)

REPORT_PATH = os.path.join(BASE_DIR, "data", "evaluation_report.json")


# ==============================================================================
# 1. საერთაშორისო NLP მეტრიკების მათემატიკური ფუნქციები (სუფთა Python)
# ==============================================================================
def compute_prf(tp: int, fp: int, fn: int) -> dict:
    """ითვლის Precision, Recall და F1-score მეტრიკებს."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_rouge_1_and_l(hypothesis: str, reference: str) -> dict:
    """ითვლის ROUGE-1 (უნიგრამების გადაფარვა) და ROUGE-L (LCS) მეტრიკებს."""
    hyp_toks = re.findall(r"[ა-ჰA-Za-z0-9]+", hypothesis.lower())
    ref_toks = re.findall(r"[ა-ჰA-Za-z0-9]+", reference.lower())
    if not hyp_toks or not ref_toks:
        return {"rouge_1_f1": 0.0, "rouge_l_f1": 0.0}

    # ROUGE-1
    hyp_cnt = Counter(hyp_toks)
    ref_cnt = Counter(ref_toks)
    overlap = sum(min(hyp_cnt[w], ref_cnt[w]) for w in hyp_cnt)
    p1 = overlap / len(hyp_toks)
    r1 = overlap / len(ref_toks)
    rouge1_f1 = (2 * p1 * r1 / (p1 + r1)) if (p1 + r1) > 0 else 0.0

    # ROUGE-L (უგრძესი საერთო ქვემიმდევრობა — Longest Common Subsequence)
    m, n = len(hyp_toks), len(ref_toks)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if hyp_toks[i - 1] == ref_toks[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    pl = lcs / m
    rl = lcs / n
    rougel_f1 = (2 * pl * rl / (pl + rl)) if (pl + rl) > 0 else 0.0

    return {
        "rouge_1_precision": round(p1, 4),
        "rouge_1_recall": round(r1, 4),
        "rouge_1_f1": round(rouge1_f1, 4),
        "rouge_l_f1": round(rougel_f1, 4),
    }


def compute_corpus_bleu(hypotheses: list, references: list, max_n: int = 4) -> float:
    """ითვლის კორპუსის BLEU ქულას (დაგლუვებით მოკლე წინადადებებისთვის)."""
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    hyp_len = 0
    ref_len = 0

    for hyp, ref in zip(hypotheses, references):
        h_toks = re.findall(r"[ა-ჰA-Za-z0-9]+", hyp.lower())
        r_toks = re.findall(r"[ა-ჰA-Za-z0-9]+", ref.lower())
        hyp_len += len(h_toks)
        ref_len += len(r_toks)

        for n in range(1, max_n + 1):
            h_ngrams = Counter(tuple(h_toks[i:i + n]) for i in range(len(h_toks) - n + 1))
            r_ngrams = Counter(tuple(r_toks[i:i + n]) for i in range(len(r_toks) - n + 1))
            for ng, cnt in h_ngrams.items():
                clipped_counts[n - 1] += min(cnt, r_ngrams[ng])
            total_counts[n - 1] += sum(h_ngrams.values())

    if hyp_len == 0:
        return 0.0

    # Brevity Penalty
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / hyp_len)

    log_prec_sum = 0.0
    for n in range(max_n):
        # Add-1 დაგლუვება n > 1-ისთვის (Chen & Cherry მეთოდი)
        if n == 0:
            p_n = clipped_counts[n] / max(total_counts[n], 1)
        else:
            p_n = (clipped_counts[n] + 1) / (total_counts[n] + 1)
        log_prec_sum += (1.0 / max_n) * math.log(max(p_n, 1e-9))

    return round(bp * math.exp(log_prec_sum), 4)


def compute_corpus_chrf(hypotheses: list, references: list, max_n: int = 6, beta: float = 2.0) -> float:
    """ითვლის chrF მეტრიკას (სიმბოლოთა 1..6-გრამების F-score, იდეალურია ქართულისთვის)."""
    precisions = []
    recalls = []

    for n in range(1, max_n + 1):
        match_total = 0
        hyp_total = 0
        ref_total = 0
        for hyp, ref in zip(hypotheses, references):
            h = re.sub(r"\s+", " ", hyp.lower().strip())
            r = re.sub(r"\s+", " ", ref.lower().strip())
            h_ng = Counter(h[i:i + n] for i in range(max(0, len(h) - n + 1)))
            r_ng = Counter(r[i:i + n] for i in range(max(0, len(r) - n + 1)))
            match_total += sum(min(h_ng[g], r_ng[g]) for g in h_ng)
            hyp_total += sum(h_ng.values())
            ref_total += sum(r_ng.values())
        if hyp_total > 0 and ref_total > 0:
            precisions.append(match_total / hyp_total)
            recalls.append(match_total / ref_total)

    if not precisions:
        return 0.0

    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    if avg_p + avg_r == 0:
        return 0.0

    beta_sq = beta ** 2
    chrf = (1 + beta_sq) * (avg_p * avg_r) / (beta_sq * avg_p + avg_r)
    return round(chrf, 4)


def compute_wer_cer(predictions: list, references: list) -> dict:
    """ითვლის WER (სიტყვების შეცდომის წილი) და CER (ასოების შეცდომის წილი)."""
    total_word_err = 0
    total_ref_words = 0
    total_char_err = 0
    total_ref_chars = 0

    for pred, ref in zip(predictions, references):
        p_words = pred.split()
        r_words = ref.split()
        # სიტყვების დონეზე ლევენშტეინის მანძილი
        m, n = len(r_words), len(p_words)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if r_words[i - 1] == p_words[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

        total_word_err += dp[m][n]
        total_ref_words += len(r_words)

        total_char_err += levenshtein_distance(ref, pred)
        total_ref_chars += len(ref)

    return {
        "WER": round(total_word_err / max(total_ref_words, 1), 4),
        "CER": round(total_char_err / max(total_ref_chars, 1), 4),
        "word_accuracy": round(1.0 - total_word_err / max(total_ref_words, 1), 4),
    }


# ==============================================================================
# 2. სრული კონვეიერის ობიექტური ტესტირება (ეტაპი 5)
# ==============================================================================
def run_full_evaluation() -> dict:
    error_log = []

    # --- 1) მართლმწერის შეფასება (Precision, Recall, F1) ---
    spell = HybridGeorgianSpellchecker()
    spell_benchmark = [
        ("სტუდენტები ეზოში სწავლობს.", "სტუდენტები ეზოში სწავლობენ."),
        ("ბავშვები ეზოში თამაშობს.", "ბავშვები ეზოში თამაშობენ."),
        ("სტუდენტი რთული ამოცანა ამოხსნა.", "სტუდენტმა რთული ამოცანა ამოხსნა."),
        ("მოსამართლე მნიშვნელოვანი გადაწყვეტილება მიიღო.", "მოსამართლემ მნიშვნელოვანი გადაწყვეტილება მიიღო."),
        ("ქართული ენაში სისტემა მორფოლოგიურ შეცდომებს ასწორებს.", "ქართულ ენაში სისტემა მორფოლოგიურ შეცდომებს ასწორებს."),
        ("პროგრამისტმა პითნის ენაზე ახალი მოდულ დაწერა.", "პროგრამისტმა პითონის ენაზე ახალი მოდული დაწერა."),
        ("მე კარგად ხარ, მაგრამ კანოი მოქალაქეების უფლებებს იცავენ.", "მე კარგად ვარ, მაგრამ კანონი მოქალაქეების უფლებებს იცავს."),
        ("ადვოკატი სასამართლოში მტკიცებულებები წარადგინა.", "ადვოკატმა სასამართლოში მტკიცებულებები წარადგინა."),
        ("კანონი მოქალაქეების ძირითად უფლებებსა და თავისუფლებებს იცავს.", "კანონი მოქალაქეების ძირითად უფლებებსა და თავისუფლებებს იცავს."),
        # უცნობი სიტყვის (OOV) შემთხვევა Error Analysis-ისთვის:
        ("ახალი ტექნოლოგიები სწრაფად ვითარდება.", "ახალი ტექნოლოგიები სწრაფად ვითარდება."),
    ]

    tp = fp = fn = 0
    for orig, gold in spell_benchmark:
        pred = spell.correct_text(orig)["corrected"]
        o_w = re.findall(r"[ა-ჰ]+", orig)
        g_w = re.findall(r"[ა-ჰ]+", gold)
        p_w = re.findall(r"[ა-ჰ]+", pred)
        for ow, gw, pw in zip(o_w, g_w, p_w):
            if ow != gw:
                if pw == gw:
                    tp += 1
                else:
                    fn += 1
                    if pw != ow:
                        fp += 1
                    error_log.append({
                        "category": "სინტაქსურ-მორფოლოგიური",
                        "module": "Spellchecker",
                        "detail": f"გამორჩენილი გასწორება: '{ow}' -> უნდა იყოს '{gw}', მიღებულია '{pw}'"
                    })
            else:
                if pw != gw:
                    fp += 1
                    error_log.append({
                        "category": "მორფოლოგიური (OOV False Positive)",
                        "module": "Spellchecker",
                        "detail": f"ლექსიკონს მიღმა სწორი სიტყვა '{ow}' შეცდომით შეიცვალა '{pw}'-ით"
                    })
    spell_metrics = compute_prf(tp, fp, fn)

    # --- 2) ინფორმაციის ამოღებისა და QA-ს შეფასება (Exact Match, Precision, Recall, F1) ---
    engine = HybridSearchEngine()
    qa = MultiHopQAAndVerifier(engine)

    single_qa_bench = [
        ("რა არის საქართველოს უზენაესი კანონი?", 13),
        ("რას არეგისტრირებს საჯარო რეესტრი?", 24),
        ("რა ანიჭებს ელექტრონულ დოკუმენტს იურიდიულ ძალას?", 22),
        ("რა აერთიანებს ციფრულ რესურსებს?", 8),
        ("ვინ წყვეტს სამართლებრივ დავებს კანონის საფუძველზე?", 18),
        ("სად გაიხსნა ახალი ლაბორატორია?", 38),
        ("რას იცავს საავტორო უფლება?", 15),
    ]
    multi_qa_bench = [
        ("რას წარმოშობს მხარეებს შორის ის, რისი დარღვევაც სამართლებრივ პასუხისმგებლობას იწვევს?", (17, 16)),
        ("ვინ ესწრება იმ ღონისძიებას, რომელიც თბილისში დღეს გაიხსნა?", (36, 37)),
        ("რას უზრუნველყოფს ის, რაც კომპანიამ მომხმარებლებს წარუდგინა?", (59, 60)),
    ]

    qa_tp = qa_fp = qa_fn = 0
    for q, gold_id in single_qa_bench:
        ans = qa.answer_single_hop(q)
        if ans.get("doc_id") == gold_id:
            qa_tp += 1
        else:
            qa_fp += 1
            qa_fn += 1

    for q, (g1, g2) in multi_qa_bench:
        ans = qa.answer_multi_hop(q)
        if ans.get("hop1_doc_id") == g1 and ans.get("hop2_doc_id") == g2:
            qa_tp += 1
        else:
            qa_fp += 1
            qa_fn += 1

    qa_metrics = compute_prf(qa_tp, qa_fp, qa_fn)
    qa_metrics["exact_match"] = round(qa_tp / (len(single_qa_bench) + len(multi_qa_bench)), 4)

    # --- 3) რეზიუმირების შეფასება (ROUGE-1, ROUGE-L) ---
    summarizer = TextRankSummarizer(engine)
    summary_items = summarizer.summarize_genre("სამეცნიერო-იურიდიული", top_n=3)
    generated_summary = " ".join(item["sentence"] for item in summary_items)
    reference_summary = (
        "სასამართლო სამართლებრივ დავებს კანონის საფუძველზე წყვეტს. "
        "ქართული ენა მორფოლოგიურად მდიდარი ენაა და მისი ციფრული მხარდაჭერა "
        "ევროპის მეტა-ქსელის კვლევით ფასდება."
    )
    rouge_metrics = compute_rouge_1_and_l(generated_summary, reference_summary)

    # --- 4) მანქანური თარგმანის შეფასება (BLEU, chrF) ---
    mt = SemanticMachineTranslator()
    mt_ka_en_bench = [
        ("მოსამართლემ გადაწყვეტილება მიიღო.", "The judge made a decision."),
        ("ადვოკატმა მტკიცებულებები წარადგინა.", "The lawyer presented evidence."),
        ("სტუდენტმა ამოცანა ამოხსნა.", "The student solved the problem."),
        ("პროგრამისტმა მოდული დაწერა.", "The programmer wrote a module."),
        ("სისტემა შეცდომებს ასწორებს.", "The system corrects errors."),
        ("პარლამენტმა კანონპროექტი დაამტკიცა.", "The parliament passed the bill."),  # სინონიმური სხვაობა (approved vs passed)
    ]
    hyps_en = [mt.translate_ka_to_en(src)["translation"] for src, _ in mt_ka_en_bench]
    refs_en = [ref for _, ref in mt_ka_en_bench]

    for (src, ref), hyp in zip(mt_ka_en_bench, hyps_en):
        if hyp != ref:
            error_log.append({
                "category": "სემანტიკური (ლექსიკური სინონიმია MT-ში)",
                "module": "Machine Translation",
                "detail": f"'{src}' -> სისტემა: '{hyp}' | ეტალონი: '{ref}'"
            })

    mt_en_ka_bench = [
        ("The judge made a decision.", "მოსამართლემ გადაწყვეტილება მიიღო."),
        ("The student solved the problem.", "სტუდენტმა ამოცანა ამოხსნა."),
        ("The system corrects errors.", "სისტემა შეცდომებს ასწორებს."),
        ("The law protects rights.", "კანონი უფლებებს იცავს."),
    ]
    hyps_ka = [mt.translate_en_to_ka(src)["translation"] for src, _ in mt_en_ka_bench]
    refs_ka = [ref for _, ref in mt_en_ka_bench]

    mt_metrics = {
        "KA_to_EN_BLEU": compute_corpus_bleu(hyps_en, refs_en),
        "KA_to_EN_chrF": compute_corpus_chrf(hyps_en, refs_en),
        "EN_to_KA_BLEU": compute_corpus_bleu(hyps_ka, refs_ka),
        "EN_to_KA_chrF": compute_corpus_chrf(hyps_ka, refs_ka),
    }

    # --- 5) მეტყველების ამოცნობის შეფასება (WER, CER) ---
    g2p_tts = GeorgianG2PAndTTS()
    asr = AcousticAnalyzerAndASR()
    vocab_words = ["კანონი", "სისტემა", "ალგორითმი", "სტუდენტი", "ენა"]
    templates = {}
    for w in vocab_words:
        clean_wav = os.path.join(AUDIO_DIR, f"{w}.wav")
        g2p_tts.synthesize_wav(w, clean_wav, noise_level=0.0)
        templates[w] = asr.extract_mfcc(clean_wav)["mean_mfcc_13"]

    # 10 სატესტო ჩანაწერი: 5 დაბალი ხმაურით (0.01) + 5 მაღალი ხმაურით (0.18)
    asr_preds = []
    asr_refs = []
    for noise_lvl, label in [(0.01, "დაბალი ხმაური"), (0.18, "მაღალი ხმაური")]:
        for w in vocab_words:
            wav_p = os.path.join(AUDIO_DIR, f"{w}_eval_{int(noise_lvl*100)}.wav")
            g2p_tts.synthesize_wav(w, wav_p, noise_level=noise_lvl)
            feat = asr.extract_mfcc(wav_p)
            pred_w, dist = asr.recognize_word(feat["mean_mfcc_13"], templates)
            asr_preds.append(pred_w)
            asr_refs.append(w)
            if pred_w != w:
                error_log.append({
                    "category": f"აკუსტიკური ({label})",
                    "module": "ASR (MFCC)",
                    "detail": f"სიტყვა '{w}' მაღალი ხმაურის გამო ამოიცნო როგორც '{pred_w}' (მანძილი={dist})"
                })

    speech_metrics = compute_wer_cer(asr_preds, asr_refs)

    report = {
        "1_spellchecker_metrics": spell_metrics,
        "2_qa_ie_metrics": qa_metrics,
        "3_summarization_rouge": rouge_metrics,
        "4_translation_bleu_chrf": mt_metrics,
        "5_speech_asr_wer_cer": speech_metrics,
        "6_error_analysis_log": error_log,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


if __name__ == "__main__":
    print("=" * 72)
    print("ეტაპი 5: რაოდენობრივი შეფასება (NLP მეტრიკები) და Error Analysis")
    print("=" * 72)

    rep = run_full_evaluation()

    s = rep["1_spellchecker_metrics"]
    q = rep["2_qa_ie_metrics"]
    r = rep["3_summarization_rouge"]
    m = rep["4_translation_bleu_chrf"]
    a = rep["5_speech_asr_wer_cer"]

    print(f"\n1. მართლმწერი (Spellchecker):  Precision={s['precision']} | Recall={s['recall']} | F1={s['f1']} (TP={s['TP']}, FP={s['FP']}, FN={s['FN']})")
    print(f"2. QA / IE (10 კითხვა):        Exact Match={q['exact_match']} | Precision={q['precision']} | Recall={q['recall']} | F1={q['f1']}")
    print(f"3. რეზიუმირება (TextRank):     ROUGE-1={r['rouge_1_f1']} | ROUGE-L={r['rouge_l_f1']}")
    print(f"4. თარგმანი KA -> EN:          BLEU={m['KA_to_EN_BLEU']} | chrF={m['KA_to_EN_chrF']}")
    print(f"   თარგმანი EN -> KA:          BLEU={m['EN_to_KA_BLEU']} | chrF={m['EN_to_KA_chrF']}")
    print(f"5. მეტყველება (ASR, 10 ცდა):   WER={a['WER']} | CER={a['CER']} | Word Accuracy={a['word_accuracy']}")

    print("\n--- შეცდომათა კლასიფიკაცია (Error Analysis) ---")
    if rep["6_error_analysis_log"]:
        for idx, err in enumerate(rep["6_error_analysis_log"], start=1):
            print(f"  [{idx}] [{err['category']}] {err['module']}: {err['detail']}")
    else:
        print("  სატესტო ნაკრებზე შეცდომა არ დაფიქსირდა.")

    print(f"\nსრული ანგარიში შენახულია: {REPORT_PATH}")