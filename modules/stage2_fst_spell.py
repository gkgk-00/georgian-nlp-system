import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

# Windows-ის ტერმინალში ქართული ასოების სწორად გამოსატანად
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus.json")


# ==============================================================================
# ნაწილი 1: სასრული ავტომატი (Finite-State Transducer - FST)
# ახდენს ქართული სახელების როგორც დაშლას (ანალიზი), ისე აწყობას (სინთეზი)
# ==============================================================================
class GeorgianFST:
    """
    სასრული ავტომატის (FST) მდგომარეობები:
      q0 (START)  --[ფუძე]-->  q1 (STEM)
      q1 (STEM)   --[რიცხვი: ε / ებ]-->  q2 (NUMBER)
      q2 (NUMBER) --[ბრუნვა: ი/მა/ს/ის/ით/ად/ო]-->  q3 (CASE)
      q3 (CASE)   --[თანდებული: ε / ში / ზე / თან / თვის]-->  q4 (ACCEPT)
    """

    STATES = ["q0_START", "q1_STEM", "q2_NUMBER", "q3_CASE", "q4_ACCEPT"]
    VOWELS = set("აეიოუ")

    TRANSITION_TABLE = [
        {"from": "q0_START",  "input": "STEM (ფუძე)",       "output": "ფუძე",        "to": "q1_STEM"},
        {"from": "q1_STEM",   "input": "<SG> (მხოლობითი)",  "output": "ε (ცარიელი)", "to": "q2_NUMBER"},
        {"from": "q1_STEM",   "input": "<PL> (მრავლობითი)", "output": "+ებ",         "to": "q2_NUMBER"},
        {"from": "q2_NUMBER", "input": "<NOM> (სახელობ.)",  "output": "+ი / ε",      "to": "q3_CASE"},
        {"from": "q2_NUMBER", "input": "<ERG> (მოთხრობ.)",  "output": "+მა / +მ",    "to": "q3_CASE"},
        {"from": "q2_NUMBER", "input": "<DAT> (მიცემითი)",  "output": "+ს",          "to": "q3_CASE"},
        {"from": "q2_NUMBER", "input": "<GEN> (ნათესაობ.)", "output": "+ის / +ს",    "to": "q3_CASE"},
        {"from": "q2_NUMBER", "input": "<INS> (მოქმედებ.)", "output": "+ით / +თი",   "to": "q3_CASE"},
        {"from": "q2_NUMBER", "input": "<ADV> (ვითარებ.)",  "output": "+ად / +დ",    "to": "q3_CASE"},
        {"from": "q2_NUMBER", "input": "<VOC> (წოდებითი)",  "output": "+ო",          "to": "q3_CASE"},
        {"from": "q3_CASE",   "input": "<NONE>",            "output": "ε (ცარიელი)", "to": "q4_ACCEPT"},
        {"from": "q3_CASE",   "input": "<IN> (ში)",         "output": "+ში",         "to": "q4_ACCEPT"},
        {"from": "q3_CASE",   "input": "<ON> (ზე)",         "output": "+ზე",         "to": "q4_ACCEPT"},
        {"from": "q3_CASE",   "input": "<WITH> (თან)",      "output": "+თან",        "to": "q4_ACCEPT"},
        {"from": "q3_CASE",   "input": "<FOR> (თვის)",      "output": "+თვის",       "to": "q4_ACCEPT"},
    ]

    KNOWN_STEMS = {
        "სტუდენტ", "კანონ", "ალგორითმ", "სახლ", "მეცნიერ", "წიგნ", "კორპუს",
        "სისტემა", "ენა", "მოსამართლე", "ადვოკატ", "პროგრამისტ", "ლექტორ",
        "უნივერსიტეტ", "დოკუმენტ", "ტექსტ", "ბაზა", "კვლევა", "მოდულ",
        "ავტობუს", "ქალაქ", "ბავშვ", "მეგობარ", "სტატია", "კონფერენცია",
        "მკვლევარ", "სასამართლო", "ხელშეკრულება", "პარლამენტ", "კომპიუტერ"
    }

    CASE_LABELS = {
        "NOM": "სახელობითი",
        "ERG": "მოთხრობითი",
        "DAT": "მიცემითი",
        "GEN": "ნათესაობითი",
        "INS": "მოქმედებითი",
        "ADV": "ვითარებითი",
        "VOC": "წოდებითი",
    }

    def generate(self, stem: str, number: str = "SG", case: str = "NOM", postposition: str = "") -> dict:
        trace = [f"q0_START -> q1_STEM('{stem}')"]
        is_vowel_stem = stem[-1] in self.VOWELS
        word = stem
        morphemes = [stem]

        if number == "PL":
            if word.endswith("ა"):
                word = word[:-1]
                morphemes = [word]
            word += "ებ"
            morphemes.append("ებ[PL]")
            is_vowel_stem = False
            trace.append("q1_STEM -> q2_NUMBER(+ებ)")
        else:
            trace.append("q1_STEM -> q2_NUMBER(ε)")

        if postposition in {"ში", "ზე", "თან"}:
            word += postposition
            morphemes.append(f"{postposition}[POSTP]")
            trace.append("q2_NUMBER -> q3_CASE(DAT:ε)")
            trace.append(f"q3_CASE -> q4_ACCEPT(+{postposition})")
        elif postposition == "თვის":
            gen_suf = "ს" if is_vowel_stem else "ის"
            word += gen_suf + "თვის"
            morphemes.extend([f"{gen_suf}[GEN]", "თვის[POSTP]"])
            trace.append(f"q2_NUMBER -> q3_CASE(+{gen_suf})")
            trace.append("q3_CASE -> q4_ACCEPT(+თვის)")
        else:
            if case == "NOM":
                suf = "" if is_vowel_stem else "ი"
            elif case == "ERG":
                suf = "მ" if is_vowel_stem else "მა"
            elif case == "DAT":
                suf = "ს"
            elif case == "GEN":
                if word.endswith("ა"):
                    word = word[:-1]
                    morphemes[0] = word
                    suf = "ის"
                else:
                    suf = "ს" if is_vowel_stem else "ის"
            elif case == "INS":
                if word.endswith("ა"):
                    word = word[:-1]
                    morphemes[0] = word
                    suf = "ით"
                else:
                    suf = "თი" if is_vowel_stem else "ით"
            elif case == "ADV":
                suf = "დ" if is_vowel_stem else "ად"
            elif case == "VOC":
                suf = "ო"
            else:
                suf = ""

            if suf:
                word += suf
                morphemes.append(f"{suf}[{case}]")
            trace.append(f"q2_NUMBER -> q3_CASE(+{suf if suf else 'ε'})")
            trace.append("q3_CASE -> q4_ACCEPT(ε)")

        return {
            "word": word,
            "segmentation": " + ".join(morphemes),
            "features": {"stem": stem, "number": number, "case": case, "postposition": postposition or "-"},
            "fst_path": " | ".join(trace),
        }

    def analyze(self, word: str) -> dict:
        patterns = [
            (r"^([ა-ჰ]{2,})ებისთვის$", "PL", "GEN", "თვის", "ებ + ის + თვის"),
            (r"^([ა-ჰ]{2,})ებში$",     "PL", "DAT", "ში",   "ებ + ში"),
            (r"^([ა-ჰ]{2,})ებზე$",     "PL", "DAT", "ზე",   "ებ + ზე"),
            (r"^([ა-ჰ]{2,})ებთან$",    "PL", "DAT", "თან",  "ებ + თან"),
            (r"^([ა-ჰ]{2,})ებმა$",     "PL", "ERG", "-",    "ებ + მა"),
            (r"^([ა-ჰ]{2,})ების$",     "PL", "GEN", "-",    "ებ + ის"),
            (r"^([ა-ჰ]{2,})ებით$",     "PL", "INS", "-",    "ებ + ით"),
            (r"^([ა-ჰ]{2,})ებად$",     "PL", "ADV", "-",    "ებ + ად"),
            (r"^([ა-ჰ]{2,})ებო$",      "PL", "VOC", "-",    "ებ + ო"),
            (r"^([ა-ჰ]{2,})ებს$",      "PL", "DAT", "-",    "ებ + ს"),
            (r"^([ა-ჰ]{2,})ები$",      "PL", "NOM", "-",    "ებ + ი"),
            (r"^([ა-ჰ]{2,})ისთვის$",   "SG", "GEN", "თვის", "ის + თვის"),
            (r"^([ა-ჰ]{2,})ში$",       "SG", "DAT", "ში",   "ში"),
            (r"^([ა-ჰ]{2,})ზე$",       "SG", "DAT", "ზე",   "ზე"),
            (r"^([ა-ჰ]{2,})თან$",      "SG", "DAT", "თან",  "თან"),
            (r"^([ა-ჰ]{2,})მა$",       "SG", "ERG", "-",    "მა"),
            (r"^([ა-ჰ]{2,}[აეოუ])მ$",  "SG", "ERG", "-",    "მ"),
            (r"^([ა-ჰ]{2,})ის$",       "SG", "GEN", "-",    "ის"),
            (r"^([ა-ჰ]{2,})ით$",       "SG", "INS", "-",    "ით"),
            (r"^([ა-ჰ]{2,})ად$",       "SG", "ADV", "-",    "ად"),
            (r"^([ა-ჰ]{2,})ს$",        "SG", "DAT", "-",    "ს"),
            (r"^([ა-ჰ]{2,})ი$",        "SG", "NOM", "-",    "ი"),
        ]

        for pattern, num, case, postp, affix_str in patterns:
            match = re.match(pattern, word)
            if match:
                stem = match.group(1)
                lemma = stem + "ა" if (stem + "ა") in self.KNOWN_STEMS else (
                    stem if stem[-1] in self.VOWELS else stem + "ი"
                )
                return {
                    "word": word,
                    "stem": stem,
                    "lemma": lemma,
                    "affixes": affix_str,
                    "number": "მრავლობითი" if num == "PL" else "მხოლობითი",
                    "case": self.CASE_LABELS[case],
                    "postposition": postp,
                    "accepted": True,
                }

        return {
            "word": word,
            "stem": word,
            "lemma": word,
            "affixes": "ε",
            "number": "მხოლობითი",
            "case": "სახელობითი",
            "postposition": "-",
            "accepted": True,
        }


# ==============================================================================
# ნაწილი 2: ჰიბრიდული მორფოლოგიურ-სინტაქსური მართლმწერი
# (ლევენშტეინის მანძილი + N-gram ენობრივი მოდელი + 28 სინტაქსური წესი)
# ==============================================================================
def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr_row = [i]
        for j, c2 in enumerate(s2, start=1):
            insert_cost = prev_row[j] + 1
            delete_cost = curr_row[j - 1] + 1
            replace_cost = prev_row[j - 1] + (0 if c1 == c2 else 1)
            curr_row.append(min(insert_cost, delete_cost, replace_cost))
        prev_row = curr_row
    return prev_row[-1]


# შუალედური სიტყვების (0-დან 4 სიტყვამდე) დაშვების შაბლონი ქვემდებარესა და ზმნას შორის
GAP = r"((?:\s+[ა-ჰ-]+){0,4}\s+)"


class HybridGeorgianSpellchecker:
    # 28 სინტაქსურ-მორფოლოგიური წესი (მუშაობს მაშინაც, როცა შუაში სხვა სიტყვებია)
    SYNTACTIC_RULES = [
        # --- ჯგუფი A: მრავლობითი ქვემდებარე + მხოლობითი ზმნა ---
        (1,  "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(სტუდენტები){GAP}სწავლობს",      r"\1\2სწავლობენ"),
        (2,  "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(სტუდენტები){GAP}ემზადება",      r"\1\2ემზადებიან"),
        (3,  "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(ბავშვები){GAP}თამაშობს",        r"\1\2თამაშობენ"),
        (4,  "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(მეცნიერები){GAP}იკვლევს",       r"\1\2იკვლევენ"),
        (5,  "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(მეცნიერები){GAP}ესწრება",       r"\1\2ესწრებიან"),
        (6,  "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(ავტობუსები){GAP}მოძრაობს",      r"\1\2მოძრაობენ"),
        (7,  "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(ავტომატები){GAP}აანალიზებს",    r"\1\2აანალიზებენ"),
        (8,  "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(სინოპტიკოსები){GAP}პროგნოზირებს", r"\1\2პროგნოზირებენ"),
        (9,  "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(სტუდენტებმა){GAP}გაიმარჯვა",    r"\1\2გაიმარჯვეს"),
        (10, "რიცხვის შეთანხმება (მრ.+ზმნა)", rf"(სპორტსმენებმა){GAP}მოიპოვა",    r"\1\2მოიპოვეს"),

        # --- ჯგუფი B: მხოლობითი ქვემდებარე + მრავლობითი ზმნა ---
        (11, "რიცხვის შეთანხმება (მხ.+ზმნა)", rf"(სტუდენტი){GAP}სწავლობენ",       r"\1\2სწავლობს"),
        (12, "რიცხვის შეთანხმება (მხ.+ზმნა)", rf"(სისტემა){GAP}ასწორებენ",        r"\1\2ასწორებს"),
        (13, "რიცხვის შეთანხმება (მხ.+ზმნა)", rf"(კანონი){GAP}იცავენ",            r"\1\2იცავს"),
        (14, "რიცხვის შეთანხმება (მხ.+ზმნა)", rf"(სასამართლო){GAP}წყვეტენ",       r"\1\2წყვეტს"),

        # --- ჯგუფი C: ერგატიული (მოთხრობითი) ბრუნვის შეთანხმება წყვეტილში ---
        (15, "ბრუნვის შეთანხმება (ერგატივი)", rf"სტუდენტი{GAP}(ამოხსნა)",         r"სტუდენტმა\1\2"),
        (16, "ბრუნვის შეთანხმება (ერგატივი)", rf"მოსამართლე{GAP}(მიიღო)",        r"მოსამართლემ\1\2"),
        (17, "ბრუნვის შეთანხმება (ერგატივი)", rf"ადვოკატი{GAP}(წარადგინა)",       r"ადვოკატმა\1\2"),
        (18, "ბრუნვის შეთანხმება (ერგატივი)", rf"პროგრამისტი{GAP}(დაწერა)",       r"პროგრამისტმა\1\2"),
        (19, "ბრუნვის შეთანხმება (ერგატივი)", rf"მეცნიერი{GAP}(გამოაქვეყნა)",     r"მეცნიერმა\1\2"),
        (20, "ბრუნვის შეთანხმება (ერგატივი)", rf"პარლამენტი{GAP}(დაამტკიცა)",     r"პარლამენტმა\1\2"),
        (21, "ბრუნვის შეთანხმება (ერგატივი)", rf"დედა{GAP}(მოამზადა)",            r"დედამ\1\2"),
        (22, "ბრუნვის შეთანხმება (ერგატივი)", rf"მამა{GAP}(იყიდა)",               r"მამამ\1\2"),

        # --- ჯგუფი D: პირის შეთანხმება ნაცვალსახელსა და ზმნას შორის ---
        (23, "პირის შეთანხმება (1-ლი პირი)",  rf"(მე){GAP}ხარ",                   r"\1\2ვარ"),
        (24, "პირის შეთანხმება (მე-2 პირი)",  rf"(შენ){GAP}ვარ",                  r"\1\2ხარ"),

        # --- ჯგუფი E: მსაზღვრელ-საზღვრულის შეთანხმება ---
        (25, "მსაზღვრელის შეთანხმება",        r"ქართული(\s+)ენაში",              r"ქართულ\1ენაში"),
        (26, "მსაზღვრელის შეთანხმება",        r"ბევრი(\s+)სტუდენტები",            r"ბევრი\1სტუდენტი"),
        (27, "მსაზღვრელის შეთანხმება",        r"ყველა(\s+)სტუდენტები",            r"ყველა\1სტუდენტი"),
        (28, "მსაზღვრელის შეთანხმება",        r"ახალი(\s+)კანონმა",               r"ახალმა\1კანონმა"),
    ]

    def __init__(self, corpus_path: str = CORPUS_PATH):
        self.vocab = Counter()
        self.bigrams = defaultdict(Counter)
        self.total_tokens = 0
        self._train_ngram_model(corpus_path)

    def _train_ngram_model(self, corpus_path: str):
        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"კორპუსი ვერ მოიძებნა: {corpus_path}. ჯერ გაუშვით stage1_corpus.py")

        with open(corpus_path, "r", encoding="utf-8") as f:
            corpus = json.load(f)

        # დამატებითი ვალიდური სიტყვაფორმები (რომ სწორ სიტყვებს ორთოგრაფიულმა შეცდომად არ აღიქვას)
        extra_valid_words = [
            "სწავლობს", "სწავლობენ", "თამაშობს", "თამაშობენ", "იკვლევს", "იკვლევენ",
            "იცავს", "იცავენ", "ასწორებს", "ასწორებენ", "წყვეტს", "წყვეტენ",
            "ემზადება", "ემზადებიან", "მოძრაობს", "მოძრაობენ", "ესწრება", "ესწრებიან",
            "სტუდენტი", "სტუდენტები", "სტუდენტმა", "მოსამართლე", "ადვოკატი",
            "პროგრამისტი", "მეცნიერი", "პარლამენტი", "დედა", "მამა", "უფლებებს",
            "ქართულ", "ახალმა", "კანონმა", "ყველა"
        ]
        for w in extra_valid_words:
            self.vocab[w] += 1

        for entry in corpus:
            words = [t["form"] for t in entry["tokens"] if t["pos"] != "PUNCT"]
            padded = ["<BOS>"] + words + ["<EOS>"]
            for w in words:
                self.vocab[w] += 1
                self.total_tokens += 1
            for i in range(len(padded) - 1):
                self.bigrams[padded[i]][padded[i + 1]] += 1

    def bigram_log_prob(self, prev_word: str, word: str, next_word: str) -> float:
        vocab_size = len(self.vocab) + 1
        p_prev = (self.bigrams[prev_word][word] + 1) / (sum(self.bigrams[prev_word].values()) + vocab_size)
        p_next = (self.bigrams[word][next_word] + 1) / (sum(self.bigrams[word].values()) + vocab_size)
        p_uni = (self.vocab[word] + 1) / (self.total_tokens + vocab_size)
        return math.log(p_prev) + math.log(p_next) + 0.5 * math.log(p_uni)

    def _suggest_spelling(self, word: str, prev_word: str, next_word: str, max_dist: int = 2) -> str:
        if word in self.vocab or len(word) <= 2:
            return word

        candidates = []
        for cand in self.vocab:
            if abs(len(cand) - len(word)) > max_dist:
                continue
            dist = levenshtein_distance(word, cand)
            if dist <= max_dist:
                score = self.bigram_log_prob(prev_word, cand, next_word) - (dist * 4.0)
                candidates.append((score, dist, cand))

        if not candidates:
            return word

        candidates.sort(key=lambda x: (-x[0], x[1]))
        return candidates[0][2]

    def correct_text(self, text: str) -> dict:
        corrections = []

        # 1) ორთოგრაფიული გასწორება (ლევენშტეინი + N-gram)
        tokens = re.findall(r"[ა-ჰ]+(?:-[ა-ჰ]+)*|[.,?!]", text)
        words_only = [t for t in tokens if t not in {".", ",", "?", "!"}]
        word_idx = 0
        corrected_tokens = []

        for tok in tokens:
            if tok in {".", ",", "?", "!"}:
                corrected_tokens.append(tok)
                continue
            prev_w = words_only[word_idx - 1] if word_idx > 0 else "<BOS>"
            next_w = words_only[word_idx + 1] if word_idx < len(words_only) - 1 else "<EOS>"
            best = self._suggest_spelling(tok, prev_w, next_w)
            if best != tok:
                corrections.append({
                    "type": "ორთოგრაფიული (ლევენშტეინი + N-gram)",
                    "wrong": tok,
                    "fixed": best,
                })
            corrected_tokens.append(best)
            word_idx += 1

        stage1_text = ""
        for tok in corrected_tokens:
            if tok in {".", ",", "?", "!"}:
                stage1_text += tok
            else:
                stage1_text += (" " if stage1_text else "") + tok

        # 2) სინტაქსურ-მორფოლოგიური წესების გამოყენება (28 წესი)
        final_text = stage1_text
        for rule_id, rule_name, pattern, replacement in self.SYNTACTIC_RULES:
            regex = rf"(?<![ა-ჰ]){pattern}(?![ა-ჰ])"
            match = re.search(regex, final_text)
            if match:
                wrong_phrase = match.group(0)
                fixed_phrase = match.expand(replacement)
                final_text = re.sub(regex, replacement, final_text, count=1)
                corrections.append({
                    "type": f"სინტაქსური წესი #{rule_id} ({rule_name})",
                    "wrong": wrong_phrase,
                    "fixed": fixed_phrase,
                })

        return {
            "original": text,
            "corrected": final_text,
            "corrections": corrections,
        }


if __name__ == "__main__":
    fst = GeorgianFST()
    print("=" * 65)
    print("ეტაპი 2.1: სასრული ავტომატი (FST) — ანალიზი და სინთეზი")
    print("=" * 65)

    print("\n--- ა) მორფოლოგიური ანალიზი (სიტყვა -> ფუძე + აფიქსები) ---")
    for sample_word in ["სტუდენტებმა", "კანონისთვის", "უნივერსიტეტში", "ენების", "მოსამართლემ"]:
        res = fst.analyze(sample_word)
        print(f"  {res['word']} -> ფუძე: '{res['stem']}', ლემა: '{res['lemma']}', "
              f"აფიქსი: [{res['affixes']}], {res['number']}, {res['case']}")

    print("\n--- ბ) მორფოლოგიური სინთეზი (ფუძე + ნიშნები -> ახალი სიტყვა) ---")
    synth_examples = [
        ("სტუდენტ", "PL", "ERG", ""),
        ("კანონ", "SG", "GEN", "თვის"),
        ("ქალაქ", "PL", "DAT", "ში"),
        ("სისტემა", "PL", "NOM", ""),
        ("მოსამართლე", "SG", "ERG", ""),
    ]
    for stem, num, case, postp in synth_examples:
        res = fst.generate(stem, num, case, postp)
        print(f"  ({stem}, {num}, {case}, '{postp}') -> {res['word']}  [{res['segmentation']}]")

    print("\n" + "=" * 65)
    print("ეტაპი 2.2: ჰიბრიდული მართლმწერი (28 წესი + N-gram + ლევენშტეინი)")
    print("=" * 65)
    spellchecker = HybridGeorgianSpellchecker()
    print(f"ლექსიკონის ზომა: {len(spellchecker.vocab)} სიტყვა | სინტაქსური წესები: {len(spellchecker.SYNTACTIC_RULES)}")

    test_sentences = [
        "სტუდენტები ეზოში სწავლობს.",
        "ბავშვები ეზოში თამაშობს.",
        "სტუდენტი რთული ამოცანა ამოხსნა.",
        "მოსამართლე მნიშვნელოვანი გადაწყვეტილება მიიღო.",
        "ქართული ენაში სისტემა მორფოლოგიურ შეცდომებს ასწორებს.",
        "პროგრამისტმა პითნის ენაზე ახალი მოდულ დაწერა.",
        "მე კარგად ხარ, მაგრამ კანოი მოქალაქეების უფლებებს იცავენ.",
    ]

    for idx, sent in enumerate(test_sentences, start=1):
        out = spellchecker.correct_text(sent)
        print(f"\n[{idx}] შეცდომით:   {out['original']}")
        print(f"    გასწორებული: {out['corrected']}")
        for c in out["corrections"]:
            print(f"      * {c['type']}: '{c['wrong']}' -> '{c['fixed']}'")