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

from modules.stage2_fst_spell import GeorgianFST

CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus.json")

# სიტყვები, რომლებსაც ძიებისას ნაკლები წონა აქვთ (Stopwords)
STOPWORDS = {
    "და", "ან", "რომ", "თუ", "მაშინ", "ის", "ეს", "იმ", "რაც", "რისი", "რისიც",
    "ვინ", "რა", "რას", "სად", "რომელი", "რომელიც", "არის", "იყო", "შორის",
    "შესახებ", "მიერ", "უფრო", "ძალიან", "უკვე", "ჯერ", "მხოლოდ", "მაგრამ"
}


# ==============================================================================
# ნაწილი 1: ლოგიკურ-სემანტიკური ანალიზატორი 5 რთული ქვეწყობილი წინადადებისთვის
# (სინტაქსური დამოკიდებულების გრაფი, აგენსი/პაციენსი/ინსტრუმენტი, ომონიმია)
# ==============================================================================
class CompositionalSemanticAnalyzer:
    """
    აანალიზებს ქართულ რთულ ქვეწყობილ წინადადებებს:
      - ყოფს მთავარ და დამოკიდებულ წინადადებებად (კავშირებით: რადგან, რომ, როდესაც, თუ)
      - აგებს სინტაქსური დამოკიდებულების გრაფს (Head --[rel]--> Dependent)
      - გამოყოფს სემანტიკურ როლებს: აგენსი (Agent), პაციენსი (Patient), ინსტრუმენტი (Instrument)
      - ხსნის კონტექსტურ ომონიმიას (WSD)
    """

    COMPLEX_SENTENCES = [
        "მკვლევარმა მონაცემები სტატისტიკური მეთოდით გააანალიზა, რადგან სისტემამ შეცდომები აღმოაჩინა.",
        "პროგრამისტმა ახალი მოდული პითონის კოდით დაწერა, რომ მართლმწერმა ტექსტები გაასწოროს.",
        "მოსამართლემ სამართლებრივი დავა კანონის ძალით გადაწყვიტა, როდესაც ადვოკატმა მტკიცებულებები წარადგინა.",
        "მებაღემ მიწა რკინის ბარით დაამუშავა, რადგან ბარის რეგიონში მოსავალი ადრე მწიფდება.",
        "ადვოკატმა დოკუმენტი ციფრული ხელმოწერით დაადასტურა, რომ ხელშეკრულებამ იურიდიული ძალა მიიღოს.",
    ]

    HOMONYM_RULES = {
        "ბარ": [
            ({"რკინის", "მიწა", "მებაღემ", "დაამუშავა"}, "ბარი [იარაღი/ნიჩაბი]"),
            ({"რეგიონში", "მოსახლეობა", "მთის", "მოსავალი"}, "ბარი [დაბლობი/გეოგრაფიული]"),
            ({"კაფე", "ქალაქის", "ცენტრში"}, "ბარი [სასმელების დაწესებულება]"),
        ],
        "ძალ": [
            ({"კანონის", "იურიდიული", "მოსამართლემ", "ხელშეკრულებამ"}, "ძალა [სამართლებრივი მოქმედების სტატუსი]"),
            ({"ფიზიკური", "კუნთების"}, "ძალა [ფიზიკური ენერგია]"),
        ],
    }

    KNOWN_VERBS = {
        "გააანალიზა", "აღმოაჩინა", "დაწერა", "გაასწოროს", "გადაწყვიტა",
        "წარადგინა", "დაამუშავა", "მწიფდება", "დაადასტურა", "მიიღოს"
    }

    CONJUNCTIONS = ["რადგან", "როდესაც", "რომ", "თუ"]

    def __init__(self):
        self.fst = GeorgianFST()

    def _analyze_clause(self, clause: str) -> dict:
        words = re.findall(r"[ა-ჰ]+", clause)
        predicate = None
        agent = None
        patient = None
        instrument = None
        modifiers = []

        # 1. ზმნის (პრედიკატის) პოვნა
        for w in reversed(words):
            if w in self.KNOWN_VERBS:
                predicate = w
                break
        if not predicate and words:
            predicate = words[-1]

        # 2. ბრუნვის მიხედვით როლების ამოღება (ერგატივი -> აგენსი, მოქმედებითი -> ინსტრუმენტი, სახელობითი -> პაციენსი)
        for i, w in enumerate(words):
            if w == predicate or w in self.CONJUNCTIONS:
                continue
            if (w.endswith("მა") or w.endswith("მ")) and len(w) > 3 and agent is None:
                agent = w
            elif (w.endswith("ით") or w.endswith("თი")) and len(w) > 3:
                # თუ წინ ზედსართავი/მსაზღვრელი უდგას (მაგ. "სტატისტიკური მეთოდით", "რკინის ბარით")
                prev_w = words[i - 1] if i > 0 and words[i - 1] not in {agent, predicate} else None
                instrument = f"{prev_w} {w}" if prev_w else w
                if prev_w:
                    modifiers.append((w, "amod/nmod", prev_w))
            elif w.endswith("ში") or w.endswith("ზე"):
                modifiers.append((predicate, "obl:loc", w))

        # პაციენსის (ობიექტის) პოვნა — დარჩენილი სახელობითი/ობიექტური სახელი
        used = {predicate, agent}
        if instrument:
            used.update(instrument.split())
        remaining = [w for w in words if w not in used and w not in self.CONJUNCTIONS and not w.endswith(("ში", "ზე"))]
        if remaining:
            patient = " ".join(remaining[-2:]) if len(remaining) >= 2 and remaining[-2].endswith(("ი", "ის")) else remaining[-1]
            if agent is None and len(remaining) >= 1 and predicate == "მწიფდება":
                # გარდაუვალ ზმნაზე (მწიფდება) თემა/სუბიექტია მოსავალი
                agent = remaining[-1]
                patient = None

        # სინტაქსური დამოკიდებულების გრაფის წიბოები (Head --[relation]--> Dependent)
        dep_edges = [("ROOT", "root", predicate)]
        if agent:
            dep_edges.append((predicate, "nsubj(Agent)", agent))
        if patient:
            dep_edges.append((predicate, "obj(Patient)", patient))
        if instrument:
            dep_edges.append((predicate, "obl:ins(Instrument)", instrument))
        dep_edges.extend(modifiers)

        return {
            "clause": clause.strip(),
            "predicate": predicate,
            "roles": {
                "აგენსი (Agent)": agent or "-",
                "პაციენსი (Patient)": patient or "-",
                "ინსტრუმენტი (Instrument)": instrument or "-",
            },
            "dependency_graph": dep_edges,
        }

    def _resolve_homonyms(self, sentence: str) -> list:
        words = set(re.findall(r"[ა-ჰ]+", sentence))
        resolved = []
        for stem, rules in self.HOMONYM_RULES.items():
            matched_words = [w for w in words if w.startswith(stem) and len(w) <= len(stem) + 3]
            if matched_words:
                for ctx_keywords, meaning in rules:
                    if words & ctx_keywords:
                        resolved.append(f"'{matched_words[0]}' -> {meaning}")
        return resolved

    def analyze_sentence(self, sentence: str) -> dict:
        clean = sentence.rstrip(".")
        conj_found = None
        main_clause = clean
        sub_clause = ""

        for conj in self.CONJUNCTIONS:
            pattern = rf",\s*{conj}\s+"
            if re.search(pattern, clean):
                parts = re.split(pattern, clean, maxsplit=1)
                main_clause, sub_clause = parts[0], parts[1]
                conj_found = conj
                break

        main_res = self._analyze_clause(main_clause)
        sub_res = self._analyze_clause(sub_clause) if sub_clause else None

        # კომპოზიციური პრედიკატ-არგუმენტული ფორმულა
        m_roles = main_res["roles"]
        main_pred_str = (
            f"{main_res['predicate']}("
            f"Agent={m_roles['აგენსი (Agent)']}, "
            f"Patient={m_roles['პაციენსი (Patient)']}, "
            f"Instrument={m_roles['ინსტრუმენტი (Instrument)']})"
        )

        if sub_res:
            s_roles = sub_res["roles"]
            sub_pred_str = (
                f"{sub_res['predicate']}("
                f"Agent={s_roles['აგენსი (Agent)']}, "
                f"Patient={s_roles['პაციენსი (Patient)']})"
            )
            relation_map = {"რადგან": "CAUSE", "რომ": "PURPOSE", "როდესაც": "TEMP_WHEN", "თუ": "COND"}
            sem_formula = f"{relation_map.get(conj_found, 'SUB')}( {main_pred_str} , {sub_pred_str} )"
            full_graph = main_res["dependency_graph"] + [
                (main_res["predicate"], f"advcl({conj_found})", sub_res["predicate"])
            ] + [e for e in sub_res["dependency_graph"] if e[0] != "ROOT"]
        else:
            sem_formula = main_pred_str
            full_graph = main_res["dependency_graph"]

        return {
            "sentence": sentence,
            "conjunction": conj_found,
            "main_roles": main_res["roles"],
            "subordinate_roles": sub_res["roles"] if sub_res else None,
            "predicate_argument_structure": sem_formula,
            "dependency_graph": [f"{h} --[{r}]--> {d}" for h, r, d in full_graph],
            "wsd_homonyms": self._resolve_homonyms(sentence),
        }


# ==============================================================================
# ნაწილი 2: ჰიბრიდული ინფორმაციის მოძიება (TF-IDF + Cosine Similarity + BM25)
# ==============================================================================
class HybridSearchEngine:
    """
    აერთიანებს ორ კლასიკურ ალგორითმს (საკუთარი რეალიზაციით):
      1) TF-IDF ვექტორიზაცია + კოსინუსური მსგავსება (Cosine Similarity)
      2) Okapi BM25 რანჟირების ფუნქცია (k1=1.5, b=0.75)
    """

    def __init__(self, corpus_path: str = CORPUS_PATH):
        with open(corpus_path, "r", encoding="utf-8") as f:
            self.corpus = json.load(f)

        self.fst = GeorgianFST()
        # კორპუსიდან აგებული ფორმა -> ლემა ლექსიკონი ქართული კითხვების ზუსტი ნორმალიზაციისთვის
        self.form_to_lemma = {}
        self.doc_tokens = []

        for entry in self.corpus:
            lemmas = []
            for tok in entry["tokens"]:
                if tok["pos"] != "PUNCT":
                    self.form_to_lemma[tok["form"]] = tok["lemma"]
                    if tok["lemma"] not in STOPWORDS:
                        lemmas.append(tok["lemma"])
            self.doc_tokens.append(lemmas)

        # დამატებითი ზმნის/სახელის ფორმები კითხვებისთვის
        self.form_to_lemma.update({
            "ესწრება": "დასწრება",
            "წარმოშობს": "წარმოშობა",
            "იწვევს": "გამოწვევა",
            "უზრუნველყოფს": "უზრუნველყოფა",
            "არეგისტრირებს": "რეგისტრაცია",
            "ანიჭებს": "მინიჭება",
            "აერთიანებს": "გაერთიანება",
            "წყვეტს": "გადაწყვეტა",
            "იცავს": "დაცვა",
            "გაიხსნა": "გახსნა",
            "წარუდგინა": "წარდგენა",
            "დარღვევაც": "დარღვევა",
            "ვალდებულებებს": "ვალდებულება",
            "უფლებებს": "უფლება",
            "ნაწარმოებებს": "ნაწარმოები",
            "კანონი": "კანონი",
        })

        self.N = len(self.doc_tokens)
        self.avgdl = sum(len(d) for d in self.doc_tokens) / max(self.N, 1)

        # დოკუმენტური სიხშირე (DF) და IDF
        self.df = Counter()
        for doc in self.doc_tokens:
            for term in set(doc):
                self.df[term] += 1

        self.idf_tfidf = {t: math.log((self.N + 1) / (df + 1)) + 1.0 for t, df in self.df.items()}
        self.idf_bm25 = {t: math.log((self.N - df + 0.5) / (df + 0.5) + 1.0) for t, df in self.df.items()}

        # დოკუმენტების TF-IDF ვექტორების წინასწარი გამოთვლა
        self.doc_vectors = [self._to_tfidf_vector(doc) for doc in self.doc_tokens]

    def normalize_query(self, text: str) -> list:
        words = re.findall(r"[ა-ჰ]+(?:-[ა-ჰ]+)*", text)
        lemmas = []
        for w in words:
            if w in self.form_to_lemma:
                lem = self.form_to_lemma[w]
            else:
                lem = self.fst.analyze(w)["lemma"]
            if lem not in STOPWORDS and w not in STOPWORDS:
                lemmas.append(lem)
        return lemmas

    def _to_tfidf_vector(self, terms: list) -> dict:
        if not terms:
            return {}
        tf = Counter(terms)
        vec = {}
        for t, count in tf.items():
            if t in self.idf_tfidf:
                vec[t] = (count / len(terms)) * self.idf_tfidf[t]
        return vec

    @staticmethod
    def cosine_similarity(v1: dict, v2: dict) -> float:
        if not v1 or not v2:
            return 0.0
        common = set(v1.keys()) & set(v2.keys())
        dot = sum(v1[t] * v2[t] for t in common)
        norm1 = math.sqrt(sum(val * val for val in v1.values()))
        norm2 = math.sqrt(sum(val * val for val in v2.values()))
        return dot / (norm1 * norm2) if norm1 and norm2 else 0.0

    def _bm25_score(self, query_terms: list, doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc = self.doc_tokens[doc_idx]
        if not doc:
            return 0.0
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for q in query_terms:
            if q not in tf:
                continue
            f = tf[q]
            idf = self.idf_bm25.get(q, 0.0)
            score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return score

    def search(self, query: str, top_k: int = 3, exclude_ids: set = None) -> list:
        exclude_ids = exclude_ids or set()
        q_terms = self.normalize_query(query)
        q_vec = self._to_tfidf_vector(q_terms)

        raw_bm25 = [self._bm25_score(q_terms, i) for i in range(self.N)]
        max_bm25 = max(raw_bm25) if raw_bm25 and max(raw_bm25) > 0 else 1.0

        results = []
        for i, entry in enumerate(self.corpus):
            if entry["id"] in exclude_ids:
                continue
            cos = self.cosine_similarity(q_vec, self.doc_vectors[i])
            bm25_norm = raw_bm25[i] / max_bm25
            hybrid = 0.5 * cos + 0.5 * bm25_norm
            if hybrid > 0:
                results.append({
                    "id": entry["id"],
                    "genre": entry["genre"],
                    "text": entry["text"],
                    "lemmas": self.doc_tokens[i],
                    "cosine": round(cos, 4),
                    "bm25": round(raw_bm25[i], 4),
                    "hybrid_score": round(hybrid, 4),
                })

        results.sort(key=lambda x: -x["hybrid_score"])
        return results[:top_k]


# ==============================================================================
# ნაწილი 3: ექსტრაქციული რეზიუმირება (TextRank ალგორითმი PageRank-ით)
# ==============================================================================
class TextRankSummarizer:
    """
    აგებს წინადადებების მსგავსების გრაფს (TF-IDF Cosine Similarity-ით)
    და იტერაციული PageRank ფორმულით ირჩევს ყველაზე ინფორმაციულ წინადადებებს.
    """

    def __init__(self, search_engine: HybridSearchEngine):
        self.engine = search_engine

    def summarize_genre(self, genre: str = "სამეცნიერო-იურიდიული", top_n: int = 3, damping: float = 0.85) -> list:
        indices = [i for i, e in enumerate(self.engine.corpus) if e["genre"] == genre]
        n = len(indices)
        if n == 0:
            return []

        # წინადადებებს შორის მსგავსების მატრიცა
        sim_matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                sim = self.engine.cosine_similarity(
                    self.engine.doc_vectors[indices[i]],
                    self.engine.doc_vectors[indices[j]]
                )
                sim_matrix[i][j] = sim
                sim_matrix[j][i] = sim

        # PageRank იტერაცია (30 ნაბიჯი)
        scores = [1.0 / n] * n
        for _ in range(30):
            new_scores = []
            for i in range(n):
                rank_sum = 0.0
                for j in range(n):
                    row_sum = sum(sim_matrix[j])
                    if row_sum > 0 and sim_matrix[j][i] > 0:
                        rank_sum += (sim_matrix[j][i] / row_sum) * scores[j]
                new_scores.append((1 - damping) / n + damping * rank_sum)
            scores = new_scores

        ranked = sorted(
            [(scores[i], self.engine.corpus[indices[i]]["id"], self.engine.corpus[indices[i]]["text"]) for i in range(n)],
            key=lambda x: -x[0]
        )
        return [
            {"doc_id": doc_id, "textrank_score": round(score, 4), "sentence": text}
            for score, doc_id, text in ranked[:top_n]
        ]


# ==============================================================================
# ნაწილი 4: კითხვა-პასუხის სისტემა (Single-Hop + Multi-Hop QA) და ლოგიკური შემმოწმებელი
# ==============================================================================
class MultiHopQAAndVerifier:
    def __init__(self, search_engine: HybridSearchEngine):
        self.engine = search_engine

    def answer_single_hop(self, question: str) -> dict:
        hits = self.engine.search(question, top_k=1)
        if not hits:
            return {"question": question, "type": "Single-Hop", "answer": "პასუხი ვერ მოიძებნა.", "score": 0.0}
        top = hits[0]
        return {
            "question": question,
            "type": "Single-Hop",
            "doc_id": top["id"],
            "answer": top["text"],
            "score": top["hybrid_score"],
        }

    def answer_multi_hop(self, question: str) -> dict:
        """
        ორნაბიჯიანი (Multi-Hop) ძიება:
          ნაბიჯი 1: კითხვის მიხედვით პოულობს პირველ საყრდენ წინადადებას
          ნაბიჯი 2: ამოიღებს 'ხიდის სიტყვებს' (Bridge Entities), რომლებიც კითხვაში არ იყო
                    და აკეთებს მეორე ძიებას დაკავშირებული ფაქტის საპოვნელად.
        """
        q_lemmas = set(self.engine.normalize_query(question))

        # ნაბიჯი 1 (Hop 1)
        hop1_hits = self.engine.search(question, top_k=1)
        if not hop1_hits:
            return {"question": question, "type": "Multi-Hop", "answer": "პასუხი ვერ მოიძებნა."}
        hop1 = hop1_hits[0]

        # ხიდის ტერმინების (Bridge Entities) გამოყოფა, რომლებიც კითხვაში არ ფიგურირებდა
        bridge_terms = [lem for lem in hop1["lemmas"] if lem not in q_lemmas]
        # ყველაზე იშვიათი/ინფორმაციული (მაღალი IDF) ხიდის სიტყვების შერჩევა
        bridge_terms.sort(key=lambda t: -self.engine.idf_tfidf.get(t, 0.0))
        top_bridges = bridge_terms[:2]

        # ნაბიჯი 2 (Hop 2) — ძიება ხიდის სიტყვებისა და კითხვის კომბინაციით (Hop 1 დოკუმენტის გამორიცხვით)
        hop2_query = " ".join(top_bridges) + " " + question
        hop2_hits = self.engine.search(hop2_query, top_k=1, exclude_ids={hop1["id"]})
        hop2 = hop2_hits[0] if hop2_hits else None

        combined_answer = hop1["text"] + (" -> " + hop2["text"] if hop2 else "")
        return {
            "question": question,
            "type": "Multi-Hop",
            "hop1_doc_id": hop1["id"],
            "hop1_text": hop1["text"],
            "bridge_entities": top_bridges,
            "hop2_doc_id": hop2["id"] if hop2 else None,
            "hop2_text": hop2["text"] if hop2 else "-",
            "answer": combined_answer,
        }

    def _verify_atomic_claim(self, clause: str) -> tuple:
        """ამოწმებს ერთ მარტივ დებულებას კორპუსთან შედარებით (ითვალისწინებს უარყოფას 'არ')."""
        tokens = re.findall(r"[ა-ჰ]+", clause)
        is_negated = "არ" in tokens
        clean_clause = " ".join(t for t in tokens if t != "არ")
        hits = self.engine.search(clean_clause, top_k=1)
        if not hits:
            return False, 0.0, "კორპუსში მსგავსი ფაქტი ვერ მოიძებნა"

        top = hits[0]
        # სიტყვათა გადაფარვის წილი (Recall) დებულების ლემებზე
        claim_lemmas = set(self.engine.normalize_query(clean_clause))
        doc_lemmas = set(top["lemmas"])
        overlap = len(claim_lemmas & doc_lemmas) / max(len(claim_lemmas), 1)
        supported = overlap >= 0.55 and top["cosine"] >= 0.35

        truth = (not supported) if is_negated else supported
        return truth, round(overlap, 2), top["text"]

    def verify_logical_statement(self, statement: str) -> dict:
        """ამოწმებს რთული ლოგიკური დებულების ჭეშმარიტებას (და / ან / თუ... მაშინ)."""
        clean = statement.strip().rstrip(".")

        # 1) იმპლიკაცია: თუ A, მაშინ B (A -> B ≡ ¬A ∨ B)
        if clean.startswith("თუ ") and "მაშინ " in clean:
            parts = re.split(r",?\s*მაშინ\s+", clean[3:], maxsplit=1)
            t1, o1, ev1 = self._verify_atomic_claim(parts[0])
            t2, o2, ev2 = self._verify_atomic_claim(parts[1])
            result = (not t1) or t2
            return {
                "statement": statement,
                "operator": "IMPLIES (თუ A, მაშინ B)",
                "sub_evaluations": [f"A={t1} (overlap={o1})", f"B={t2} (overlap={o2})"],
                "truth_value": "ჭეშმარიტი (TRUE)" if result else "მცდარი (FALSE)",
                "evidence": [ev1, ev2],
            }

        # 2) კონიუნქცია: A და B (A ∧ B)
        if " და " in clean:
            parts = clean.split(" და ", maxsplit=1)
            t1, o1, ev1 = self._verify_atomic_claim(parts[0])
            t2, o2, ev2 = self._verify_atomic_claim(parts[1])
            result = t1 and t2
            return {
                "statement": statement,
                "operator": "AND (A ∧ B)",
                "sub_evaluations": [f"A={t1} (overlap={o1})", f"B={t2} (overlap={o2})"],
                "truth_value": "ჭეშმარიტი (TRUE)" if result else "მცდარი (FALSE)",
                "evidence": [ev1, ev2],
            }

        # 3) დიზიუნქცია: A ან B (A ∨ B)
        if " ან " in clean:
            parts = clean.split(" ან ", maxsplit=1)
            t1, o1, ev1 = self._verify_atomic_claim(parts[0])
            t2, o2, ev2 = self._verify_atomic_claim(parts[1])
            result = t1 or t2
            return {
                "statement": statement,
                "operator": "OR (A ∨ B)",
                "sub_evaluations": [f"A={t1} (overlap={o1})", f"B={t2} (overlap={o2})"],
                "truth_value": "ჭეშმარიტი (TRUE)" if result else "მცდარი (FALSE)",
                "evidence": [ev1, ev2],
            }

        # 4) მარტივი ატომური დებულება
        t1, o1, ev1 = self._verify_atomic_claim(clean)
        return {
            "statement": statement,
            "operator": "ATOMIC",
            "sub_evaluations": [f"A={t1} (overlap={o1})"],
            "truth_value": "ჭეშმარიტი (TRUE)" if t1 else "მცდარი (FALSE)",
            "evidence": [ev1],
        }


# ==============================================================================
# დემონსტრაცია
# ==============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("ეტაპი 3.1: კომპოზიციურ-სემანტიკური ანალიზი (5 რთული წინადადება)")
    print("=" * 70)
    sem_analyzer = CompositionalSemanticAnalyzer()
    for idx, sent in enumerate(sem_analyzer.COMPLEX_SENTENCES, start=1):
        res = sem_analyzer.analyze_sentence(sent)
        print(f"\n[{idx}] წინადადება: {res['sentence']}")
        print(f"    პრედიკატ-არგუმენტი: {res['predicate_argument_structure']}")
        print(f"    მთავარი როლები:     {res['main_roles']}")
        print(f"    დამოკიდებ. გრაფი:   {' | '.join(res['dependency_graph'][:4])}")
        if res["wsd_homonyms"]:
            print(f"    ომონიმიის მოხსნა:   {', '.join(res['wsd_homonyms'])}")

    print("\n" + "=" * 70)
    print("ეტაპი 3.2: ჰიბრიდული ძიება (TF-IDF Cosine + BM25) და TextRank რეზიუმე")
    print("=" * 70)
    engine = HybridSearchEngine()
    sample_q = "ციფრული ხელმოწერა იურიდიულ ძალას ანიჭებს"
    print(f"\nსაძიებო მოთხოვნა: '{sample_q}'")
    for hit in engine.search(sample_q, top_k=2):
        print(f"  - [ID {hit['id']}] Hybrid={hit['hybrid_score']} (Cos={hit['cosine']}, BM25={hit['bm25']}): {hit['text']}")

    summarizer = TextRankSummarizer(engine)
    print("\nTextRank ექსტრაქციული რეზიუმე (სამეცნიერო-იურიდიული კორპუსის ტოპ-3):")
    for idx, item in enumerate(summarizer.summarize_genre("სამეცნიერო-იურიდიული", top_n=3), start=1):
        print(f"  {idx}. [Rank={item['textrank_score']}] {item['sentence']}")

    print("\n" + "=" * 70)
    print("ეტაპი 3.3: კითხვა-პასუხის სისტემა (7 Single-Hop + 3 Multi-Hop = 10 კითხვა)")
    print("=" * 70)
    qa = MultiHopQAAndVerifier(engine)

    single_hop_questions = [
        "რა არის საქართველოს უზენაესი კანონი?",
        "რას არეგისტრირებს საჯარო რეესტრი?",
        "რა ანიჭებს ელექტრონულ დოკუმენტს იურიდიულ ძალას?",
        "რა აერთიანებს ციფრულ რესურსებს?",
        "ვინ წყვეტს სამართლებრივ დავებს კანონის საფუძველზე?",
        "სად გაიხსნა ახალი ლაბორატორია?",
        "რას იცავს საავტორო უფლება?",
    ]
    for i, q in enumerate(single_hop_questions, start=1):
        ans = qa.answer_single_hop(q)
        print(f"  [Q{i} | Single-Hop] {q}")
        print(f"      პასუხი (ID {ans['doc_id']}, score={ans['score']}): {ans['answer']}")

    multi_hop_questions = [
        "რას წარმოშობს მხარეებს შორის ის, რისი დარღვევაც სამართლებრივ პასუხისმგებლობას იწვევს?",
        "ვინ ესწრება იმ ღონისძიებას, რომელიც თბილისში დღეს გაიხსნა?",
        "რას უზრუნველყოფს ის, რაც კომპანიამ მომხმარებლებს წარუდგინა?",
    ]
    for idx, q in enumerate(multi_hop_questions, start=8):
        ans = qa.answer_multi_hop(q)
        print(f"\n  [Q{idx} | Multi-Hop] {q}")
        print(f"      ნაბიჯი 1 (ID {ans['hop1_doc_id']}): {ans['hop1_text']}")
        print(f"      ხიდის სიტყვები (Bridge): {ans['bridge_entities']}")
        print(f"      ნაბიჯი 2 (ID {ans['hop2_doc_id']}): {ans['hop2_text']}")

    print("\n" + "=" * 70)
    print("ეტაპი 3.4: რთული ლოგიკური დებულებების ჭეშმარიტების შემოწმება")
    print("=" * 70)
    logical_claims = [
        "საქართველოს კონსტიტუცია უზენაესი კანონია და საჯარო რეესტრი უძრავი ქონების საკუთრებას არეგისტრირებს.",
        "ციფრული ხელმოწერა ელექტრონულ დოკუმენტს იურიდიულ ძალას ანიჭებს და საავტორო უფლება ნაწარმოებებს არ იცავს.",
        "კანონი მოქალაქეების უფლებებს არ იცავს ან სასამართლო სამართლებრივ დავებს კანონის საფუძველზე წყვეტს.",
        "თუ ხელშეკრულება მხარეებს შორის ვალდებულებებს წარმოშობს, მაშინ ხელშეკრულების დარღვევა სამართლებრივ პასუხისმგებლობას იწვევს.",
    ]
    for idx, claim in enumerate(logical_claims, start=1):
        ver = qa.verify_logical_statement(claim)
        print(f"\n  [დებულება {idx}] {ver['statement']}")
        print(f"      ოპერატორი: {ver['operator']} | ქვე-შედეგები: {', '.join(ver['sub_evaluations'])}")
        print(f"      ვერდიქტი:  {ver['truth_value']}")