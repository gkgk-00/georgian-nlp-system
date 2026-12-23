import cmath
import json
import math
import os
import random
import re
import struct
import sys
import wave

# Windows-ის ტერმინალში ქართული ასოების და მათემატიკური სიმბოლოების (∀, ∃, →) გამოსატანად
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from modules.stage2_fst_spell import GeorgianFST

AUDIO_DIR = os.path.join(BASE_DIR, "data", "audio")


# ==============================================================================
# ნაწილი 1: სინტაქსურად მართული თარგმნა პირველი რიგის პრედიკატთა ლოგიკაში (FOL)
# ==============================================================================
class GeorgianToFOLTranslator:
    """
    Syntax-Directed Translation (SDT):
    5 განსხვავებული გრამატიკული სტრუქტურის ქართულ დებულებას
    ავტომატურად გარდაქმნის პირველი რიგის პრედიკატთა ლოგიკის (FOL) ფორმულებად.
    """

    PREDICATE_DICT = {
        "სტუდენტი": "Student",
        "მკვლევარი": "Researcher",
        "ალგორითმი": "Algorithm",
        "სწრაფი": "Fast",
        "კანონი": "Law",
        "უსამართლო": "Unfair",
        "დოკუმენტი": "Document",
        "ციფრული": "Digital",
        "იურიდიული": "Legal",
        "პროგრამისტი": "Programmer",
        "წერს": "Writes",
        "კოდს": "Code",
        "ქმნის": "Creates",
        "სისტემას": "System",
        "მეცნიერი": "Scientist",
        "სისტემა": "System",
        "ავტომატური": "Automatic",
    }

    SAMPLE_STATEMENTS = [
        "ყველა სტუდენტი არის მკვლევარი.",
        "არსებობს ალგორითმი, რომელიც არის სწრაფი.",
        "არცერთი კანონი არ არის უსამართლო.",
        "თუ დოკუმენტი არის ციფრული, მაშინ დოკუმენტი არის იურიდიული.",
        "ყველა პროგრამისტი, რომელიც წერს კოდს, ქმნის სისტემას.",
    ]

    def _to_pred(self, word: str) -> str:
        return self.PREDICATE_DICT.get(word, word.capitalize())

    def translate(self, sentence: str) -> dict:
        clean = sentence.strip().rstrip(".")

        # სტრუქტურა 1: უნივერსალური კვანტორი ("ყველა X არის Y")
        m = re.match(r"^ყველა\s+([ა-ჰ]+)\s+არის\s+([ა-ჰ]+)$", clean)
        if m:
            p, q = self._to_pred(m.group(1)), self._to_pred(m.group(2))
            return {
                "georgian": sentence,
                "structure": "უნივერსალური კვანტორი (ყველა)",
                "sdt_rule": "S -> 'ყველა' NP 'არის' VP  =>  ∀x (NP(x) → VP(x))",
                "fol_formula": f"∀x ({p}(x) → {q}(x))",
            }

        # სტრუქტურა 2: ეგზისტენციალური კვანტორი ("არსებობს X, რომელიც არის Y")
        m = re.match(r"^არსებობს\s+([ა-ჰ]+),\s*რომელიც\s+არის\s+([ა-ჰ]+)$", clean)
        if m:
            p, q = self._to_pred(m.group(1)), self._to_pred(m.group(2))
            return {
                "georgian": sentence,
                "structure": "ეგზისტენციალური კვანტორი (არსებობს)",
                "sdt_rule": "S -> 'არსებობს' NP ', რომელიც არის' ADJ  =>  ∃x (NP(x) ∧ ADJ(x))",
                "fol_formula": f"∃x ({p}(x) ∧ {q}(x))",
            }

        # სტრუქტურა 3: უარყოფითი უნივერსალური კვანტორი ("არცერთი X არ არის Y")
        m = re.match(r"^არცერთი\s+([ა-ჰ]+)\s+არ\s+არის\s+([ა-ჰ]+)$", clean)
        if m:
            p, q = self._to_pred(m.group(1)), self._to_pred(m.group(2))
            return {
                "georgian": sentence,
                "structure": "უარყოფითი კვანტორი (არცერთი... არ)",
                "sdt_rule": "S -> 'არცერთი' NP 'არ არის' ADJ  =>  ∀x (NP(x) → ¬ADJ(x))",
                "fol_formula": f"∀x ({p}(x) → ¬{q}(x))",
            }

        # სტრუქტურა 4: პირობითი იმპლიკაცია ("თუ X არის Y, მაშინ X არის Z")
        m = re.match(r"^თუ\s+([ა-ჰ]+)\s+არის\s+([ა-ჰ]+),\s*მაშინ\s+([ა-ჰ]+)\s+არის\s+([ა-ჰ]+)$", clean)
        if m:
            n1, p1, n2, p2 = (
                self._to_pred(m.group(1)),
                self._to_pred(m.group(2)),
                self._to_pred(m.group(3)),
                self._to_pred(m.group(4)),
            )
            if n1 == n2:
                formula = f"∀x (({n1}(x) ∧ {p1}(x)) → {p2}(x))"
            else:
                formula = f"∀x ({n1}(x) ∧ {p1}(x)) → ∀y ({n2}(y) → {p2}(y))"
            return {
                "georgian": sentence,
                "structure": "პირობითი კავშირი (თუ... მაშინ)",
                "sdt_rule": "S -> 'თუ' NP 'არის' P ', მაშინ' NP 'არის' Q  =>  ∀x ((NP(x) ∧ P(x)) → Q(x))",
                "fol_formula": formula,
            }

        # სტრუქტურა 5: რთული რელაციური წინადადება ორარგუმენტიანი პრედიკატებით
        m = re.match(r"^ყველა\s+([ა-ჰ]+),\s*რომელიც\s+([ა-ჰ]+)\s+([ა-ჰ]+),\s*([ა-ჰ]+)\s+([ა-ჰ]+)$", clean)
        if m:
            subj = self._to_pred(m.group(1))
            v1, o1 = self._to_pred(m.group(2)), self._to_pred(m.group(3))
            v2, o2 = self._to_pred(m.group(4)), self._to_pred(m.group(5))
            return {
                "georgian": sentence,
                "structure": "რთული რელაციური კვანტორი (∀ + ∃ + ბინარული პრედიკატი)",
                "sdt_rule": "S -> 'ყველა' N ', რომელიც' V1 O1 ',' V2 O2  =>  ∀x ((N(x) ∧ ∃y(O1(y)∧V1(x,y))) → ∃z(O2(z)∧V2(x,z)))",
                "fol_formula": f"∀x (({subj}(x) ∧ ∃y ({o1}(y) ∧ {v1}(x, y))) → ∃z ({o2}(z) ∧ {v2}(x, z)))",
            }

        return {
            "georgian": sentence,
            "structure": "უცნობი სტრუქტურა",
            "sdt_rule": "-",
            "fol_formula": "UNKNOWN",
        }


# ==============================================================================
# ნაწილი 2: გრაფემა-ფონემა (G2P) და ფორმანტული TTS სინთეზატორი
# ==============================================================================
class GeorgianG2PAndTTS:
    """
    ქართული ენის გრაფემა-ფონემა (G2P) გარდამქმნელი IPA ფონემებში,
    დამარცვლა და ფორმანტული სინთეზი რეალური .wav ფაილების გენერაციით.
    """

    # ქართული 33 ასოს ზუსტი IPA ფონეტიკური შესატყვისი
    G2P_MAP = {
        "ა": "ɑ",   "ბ": "b",   "გ": "ɡ",   "დ": "d",   "ე": "ɛ",
        "ვ": "v",   "ზ": "z",   "თ": "tʰ",  "ი": "i",   "კ": "kʼ",
        "ლ": "l",   "მ": "m",   "ნ": "n",   "ო": "ɔ",   "პ": "pʼ",
        "ჟ": "ʒ",   "რ": "r",   "ს": "s",   "ტ": "tʼ",  "უ": "u",
        "ფ": "pʰ",  "ქ": "kʰ",  "ღ": "ʁ",   "ყ": "qʼ",  "შ": "ʃ",
        "ჩ": "tʃʰ", "ც": "tsʰ", "ძ": "dz",  "წ": "tsʼ", "ჭ": "tʃʼ",
        "ხ": "χ",   "ჯ": "dʒ",  "ჰ": "h",
    }

    VOWELS = set("აეიოუ")
    EJECTIVES = set("კპტყწჭ")

    # ქართული ხმოვნების აკუსტიკური ფორმანტული სიხშირეები (F1, F2, F3 ჰერცებში)
    VOWEL_FORMANTS = {
        "ა": (750, 1250, 2500),
        "ე": (500, 1850, 2550),
        "ი": (300, 2300, 3000),
        "ო": (480, 900,  2400),
        "უ": (320, 750,  2300),
    }

    def grapheme_to_phoneme(self, text: str) -> dict:
        words = re.findall(r"[ა-ჰ]+", text)
        ipa_words = []
        syllable_words = []
        ejective_count = 0

        for w in words:
            ipa = "".join(self.G2P_MAP.get(ch, ch) for ch in w)
            ipa_words.append(ipa)
            ejective_count += sum(1 for ch in w if ch in self.EJECTIVES)
            syllable_words.append(self._syllabify(w))

        return {
            "text": text,
            "ipa": "/" + " ".join(ipa_words) + "/",
            "syllables": " ".join(syllable_words),
            "ejective_consonants": ejective_count,
        }

    def _syllabify(self, word: str) -> str:
        """ქართული სიტყვის მარტივი ფონეტიკური დამარცვლა (თითო ხმოვანი = ერთი მარცვალი)."""
        syllables = []
        current = ""
        for i, ch in enumerate(word):
            current += ch
            if ch in self.VOWELS:
                # თუ შემდეგი ასოები თანხმოვნებია და მერე კიდევ ხმოვანია, მარცვალი იყოფა
                rest = word[i + 1:]
                if any(c in self.VOWELS for c in rest):
                    syllables.append(current)
                    current = ""
        if current:
            if syllables and not any(c in self.VOWELS for c in current):
                syllables[-1] += current
            else:
                syllables.append(current)
        return "-".join(syllables)

    def synthesize_wav(self, word: str, filepath: str, sample_rate: int = 8000, noise_level: float = 0.0) -> str:
        """
        ფორმანტული TTS სინთეზი: ქმნის .wav აუდიოფაილს სიტყვის ფონემების მიხედვით.
        ხმოვნები გენერირდება F1/F2/F3 ფორმანტებით, თანხმოვნები — მოკლე იმპულსებით.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        samples = []
        rng = random.Random(hash(word) + int(noise_level * 1000))

        for ch in word:
            if ch in self.VOWEL_FORMANTS:
                f1, f2, f3 = self.VOWEL_FORMANTS[ch]
                dur = 0.09  # 90 მწმ თითო ხმოვანზე
                n_samp = int(sample_rate * dur)
                for n in range(n_samp):
                    t = n / sample_rate
                    env = math.sin(math.pi * n / n_samp)  # გლუვი დაწყება/დასრულება
                    val = (
                        0.50 * math.sin(2 * math.pi * f1 * t)
                        + 0.30 * math.sin(2 * math.pi * f2 * t)
                        + 0.15 * math.sin(2 * math.pi * f3 * t)
                    ) * env
                    if noise_level > 0:
                        val += rng.uniform(-noise_level, noise_level)
                    samples.append(val)
            elif ch in self.G2P_MAP:
                # თანხმოვნისთვის უნიკალური საბაზო სიხშირე მისი ასოს კოდის მიხედვით
                base_f = 1100 + (ord(ch) - ord("ა")) * 75
                dur = 0.04  # 40 მწმ თითო თანხმოვანზე
                n_samp = int(sample_rate * dur)
                for n in range(n_samp):
                    t = n / sample_rate
                    env = math.sin(math.pi * n / n_samp)
                    val = 0.25 * math.sin(2 * math.pi * base_f * t) * env
                    if noise_level > 0:
                        val += rng.uniform(-noise_level, noise_level)
                    samples.append(val)

        # 16-ბიტიან PCM WAV ფორმატში ჩაწერა
        with wave.open(filepath, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            raw = bytearray()
            for s in samples:
                clamped = max(-1.0, min(1.0, s))
                raw.extend(struct.pack("<h", int(clamped * 32000)))
            wf.writeframes(bytes(raw))

        return filepath


# ==============================================================================
# ნაწილი 3: აკუსტიკური ანალიზი (სპექტროგრამა + MFCC) და ASR ამომცნობი (სუფთა Python)
# ==============================================================================
class AcousticAnalyzerAndASR:
    """
    სუფთა Python-ით განხორციელებული აკუსტიკური ანალიზი:
      - WAV სიგნალის წაკითხვა და ფრეიმებად დაყოფა (Hamming window)
      - სწრაფი ფურიეს გარდაქმნა (Cooley-Tukey FFT) -> სპექტროგრამა
      - მელ-ფილტრების ბანკი (20 ფილტრი) + DCT-II -> 13 MFCC კოეფიციენტი
      - აკუსტიკური ASR პროტოტიპი MFCC შაბლონების შედარებით
    """

    @staticmethod
    def read_wav(filepath: str) -> tuple:
        with wave.open(filepath, "r") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            samples = [val / 32768.0 for (val,) in struct.iter_unpack("<h", raw)]
        return sr, samples

    @staticmethod
    def fft(x: list) -> list:
        """რეკურსიული Cooley-Tukey სწრაფი ფურიეს გარდაქმნა (N უნდა იყოს 2-ის ხარისხი)."""
        n = len(x)
        if n <= 1:
            return x
        even = AcousticAnalyzerAndASR.fft(x[0::2])
        odd = AcousticAnalyzerAndASR.fft(x[1::2])
        t = [cmath.exp(-2j * math.pi * k / n) * odd[k] for k in range(n // 2)]
        return [even[k] + t[k] for k in range(n // 2)] + [even[k] - t[k] for k in range(n // 2)]

    @staticmethod
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    @staticmethod
    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def extract_mfcc(self, filepath: str, frame_size: int = 256, hop_size: int = 128,
                     n_mels: int = 20, n_mfcc: int = 13) -> dict:
        sr, samples = self.read_wav(filepath)
        if len(samples) < frame_size:
            samples += [0.0] * (frame_size - len(samples))

        # Hamming-ის ფანჯარა
        window = [0.54 - 0.46 * math.cos(2 * math.pi * n / (frame_size - 1)) for n in range(frame_size)]

        # მელ-ფილტრების საზღვრები
        low_mel = self.hz_to_mel(0)
        high_mel = self.hz_to_mel(sr / 2)
        mel_points = [low_mel + i * (high_mel - low_mel) / (n_mels + 1) for i in range(n_mels + 2)]
        hz_points = [self.mel_to_hz(m) for m in mel_points]
        bins = [int(math.floor((frame_size + 1) * hz / sr)) for hz in hz_points]

        # სამკუთხა მელ-ფილტრები
        filterbank = []
        n_fft_bins = frame_size // 2 + 1
        for m in range(1, n_mels + 1):
            filt = [0.0] * n_fft_bins
            left, center, right = bins[m - 1], bins[m], bins[m + 1]
            for k in range(left, center):
                if center > left and k < n_fft_bins:
                    filt[k] = (k - left) / (center - left)
            for k in range(center, right):
                if right > center and k < n_fft_bins:
                    filt[k] = (right - k) / (right - center)
            filterbank.append(filt)

        mfcc_frames = []
        spectrogram_energies = []

        for start in range(0, len(samples) - frame_size + 1, hop_size):
            frame = [samples[start + i] * window[i] for i in range(frame_size)]
            spec = self.fft(frame)[:n_fft_bins]
            power_spec = [(abs(c) ** 2) / frame_size for c in spec]
            spectrogram_energies.append(sum(power_spec))

            # მელ-ენერგიები + ლოგარითმი
            mel_energies = []
            for filt in filterbank:
                energy = sum(power_spec[k] * filt[k] for k in range(n_fft_bins))
                mel_energies.append(math.log(energy + 1e-2))

            # DCT-II -> MFCC კოეფიციენტები
            mfccs = []
            for k in range(n_mfcc):
                val = sum(
                    mel_energies[m] * math.cos(math.pi * k * (m + 0.5) / n_mels)
                    for m in range(n_mels)
                )
                mfccs.append(val)
            mfcc_frames.append(mfccs)

        # საშუალო MFCC ვექტორი (მთელი სიტყვის აკუსტიკური "ანაბეჭდი")
        mean_mfcc = [
            round(sum(frame[k] for frame in mfcc_frames) / len(mfcc_frames), 3)
            for k in range(n_mfcc)
        ]

        return {
            "filepath": os.path.basename(filepath),
            "sample_rate": sr,
            "duration_sec": round(len(samples) / sr, 3),
            "num_frames": len(mfcc_frames),
            "avg_spectrogram_energy": round(sum(spectrogram_energies) / len(spectrogram_energies), 4),
            "mean_mfcc_13": mean_mfcc,
        }

    @staticmethod
    def euclidean_distance(v1: list, v2: list) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

    def recognize_word(self, test_mfcc: list, acoustic_templates: dict) -> tuple:
        """ამოიცნობს სიტყვას MFCC ვექტორის უახლოეს შაბლონთან შედარებით."""
        best_word = None
        best_dist = float("inf")
        for word, template_vec in acoustic_templates.items():
            dist = self.euclidean_distance(test_mfcc, template_vec)
            if dist < best_dist:
                best_dist = dist
                best_word = word
        return best_word, round(best_dist, 3)


# ==============================================================================
# ნაწილი 4: ორმხრივი სემანტიკური მანქანური თარგმანი (ქართული <-> ინგლისური)
# ==============================================================================
class SemanticMachineTranslator:
    """
    სტრუქტურულ-სემანტიკური (Transfer-Based) მანქანური მთარგმნელი:
      - KA -> EN: აანალიზებს ქართულ SOV წინადადებას და გარდაქმნის ინგლისურ SVO-დ
      - EN -> KA: აანალიზებს ინგლისურ SVO წინადადებას და GeorgianFST-ის დახმარებით
                  აწყობს სწორ ქართულ SOV წინადადებას (ერგატივისა და ბრუნვების დაცვით!)
    """

    # (ქართული ფუძე) -> (ინგლისური მხოლობითი, ინგლისური მრავლობითი, არტიკლი ობიექტისთვის)
    NOUN_LEXICON = {
        "მოსამართლე": ("judge", "judges", "the"),
        "გადაწყვეტილება": ("decision", "decisions", "a"),
        "ადვოკატ": ("lawyer", "lawyers", "the"),
        "მტკიცებულება": ("evidence", "evidence", ""),
        "სტუდენტ": ("student", "students", "the"),
        "ამოცანა": ("problem", "problems", "the"),
        "პროგრამისტ": ("programmer", "programmers", "the"),
        "მოდულ": ("module", "modules", "a"),
        "სისტემა": ("system", "systems", "the"),
        "შეცდომა": ("error", "errors", ""),
        "კანონ": ("law", "laws", "the"),
        "უფლება": ("right", "rights", ""),
        "მეცნიერ": ("scientist", "scientists", "the"),
        "კვლევა": ("research", "researches", "the"),
        "პარლამენტ": ("parliament", "parliaments", "the"),
        "კანონპროექტ": ("bill", "bills", "the"),
    }

    # ქართული ზმნა -> (ინგლისური ფორმა, დრო: PRESENT/PAST)
    VERB_LEXICON_KA_EN = {
        "მიიღო": ("made", "PAST"),
        "წარადგინა": ("presented", "PAST"),
        "ამოხსნა": ("solved", "PAST"),
        "დაწერა": ("wrote", "PAST"),
        "ასწორებს": ("corrects", "PRESENT"),
        "იცავს": ("protects", "PRESENT"),
        "გამოაქვეყნა": ("published", "PAST"),
        "დაამტკიცა": ("approved", "PAST"),
    }

    def __init__(self):
        self.fst = GeorgianFST()
        self.verb_en_ka = {en: (ka, tense) for ka, (en, tense) in self.VERB_LEXICON_KA_EN.items()}
        self.noun_en_ka = {}
        for stem, (sg, pl, _) in self.NOUN_LEXICON.items():
            self.noun_en_ka[sg] = (stem, "SG")
            if pl != sg:
                self.noun_en_ka[pl] = (stem, "PL")

    def _lookup_ka_noun(self, word: str) -> tuple:
        """პოულობს ქართული არსებითი სახელის ფუძესა და რიცხვს FST-ის დახმარებით."""
        # ჯერ FST ანალიზი
        analysis = self.fst.analyze(word)
        stem = analysis["stem"]
        is_plural = (analysis["number"] == "მრავლობითი")

        if stem in self.NOUN_LEXICON:
            return stem, is_plural
        if (stem + "ა") in self.NOUN_LEXICON:
            return stem + "ა", is_plural
        if word in self.NOUN_LEXICON:
            return word, False
        # შემოწმება -მ/-მა დაბოლოების გარეშე
        for known in self.NOUN_LEXICON:
            if word.startswith(known[:4]):
                return known, is_plural
        return word, is_plural

    def translate_ka_to_en(self, sentence: str) -> dict:
        """ქართული (SOV) -> ინგლისური (SVO) სემანტიკური თარგმანი."""
        words = re.findall(r"[ა-ჰ]+", sentence)
        if len(words) < 3:
            return {"source": sentence, "translation": sentence, "transfer": "N/A"}

        ka_subj, ka_obj, ka_verb = words[0], words[1], words[-1]
        en_verb, tense = self.VERB_LEXICON_KA_EN.get(ka_verb, (ka_verb, "PRESENT"))

        subj_stem, subj_pl = self._lookup_ka_noun(ka_subj)
        obj_stem, obj_pl = self._lookup_ka_noun(ka_obj)

        en_subj = self.NOUN_LEXICON[subj_stem][1 if subj_pl else 0] if subj_stem in self.NOUN_LEXICON else ka_subj
        if obj_stem in self.NOUN_LEXICON:
            en_obj_word = self.NOUN_LEXICON[obj_stem][1 if obj_pl else 0]
            art = "" if obj_pl else self.NOUN_LEXICON[obj_stem][2]
            en_obj = f"{art} {en_obj_word}".strip()
        else:
            en_obj = ka_obj

        # სინტაქსური გადაწყობა: SOV -> SVO
        translated = f"The {en_subj} {en_verb} {en_obj}."
        return {
            "source": sentence,
            "translation": translated,
            "transfer": f"SOV({ka_subj}, {ka_obj}, {ka_verb}) -> SVO(The {en_subj}, {en_verb}, {en_obj}) [{tense}]",
        }

    def translate_en_to_ka(self, sentence: str) -> dict:
        """ინგლისური (SVO) -> ქართული (SOV) სემანტიკური თარგმანი FST სინთეზით."""
        words = [w.lower() for w in re.findall(r"[A-Za-z]+", sentence) if w.lower() not in {"the", "a", "an"}]
        if len(words) < 3:
            return {"source": sentence, "translation": sentence, "transfer": "N/A"}

        en_subj, en_verb, en_obj = words[0], words[1], words[2]
        ka_verb, tense = self.verb_en_ka.get(en_verb, (en_verb, "PRESENT"))

        subj_stem, subj_num = self.noun_en_ka.get(en_subj, (en_subj, "SG"))
        obj_stem, obj_num = self.noun_en_ka.get(en_obj, (en_obj, "SG"))

        # ქართული ბრუნვების წესი:
        # წარსულში (წყვეტილი/PAST): ქვემდებარე -> მოთხრობითი (ERG), ობიექტი -> სახელობითი (NOM)
        # აწმყოში (PRESENT):        ქვემდებარე -> სახელობითი (NOM), ობიექტი -> მიცემითი (DAT)
        if tense == "PAST":
            ka_subj = self.fst.generate(subj_stem, subj_num, "ERG")["word"]
            ka_obj = self.fst.generate(obj_stem, obj_num, "NOM")["word"]
        else:
            ka_subj = self.fst.generate(subj_stem, subj_num, "NOM")["word"]
            ka_obj = self.fst.generate(obj_stem, obj_num, "DAT")["word"]

        # სინტაქსური გადაწყობა: SVO -> SOV
        translated = f"{ka_subj} {ka_obj} {ka_verb}."
        return {
            "source": sentence,
            "translation": translated,
            "transfer": f"SVO({en_subj}, {en_verb}, {en_obj}) -> SOV({ka_subj}[{'ERG' if tense=='PAST' else 'NOM'}], {ka_obj}[{'NOM' if tense=='PAST' else 'DAT'}], {ka_verb})",
        }


# ==============================================================================
# დემონსტრაცია
# ==============================================================================
if __name__ == "__main__":
    print("=" * 72)
    print("ეტაპი 4.1: სინტაქსურად მართული თარგმნა პრედიკატთა ლოგიკაში (FOL)")
    print("=" * 72)
    fol = GeorgianToFOLTranslator()
    for idx, sent in enumerate(fol.SAMPLE_STATEMENTS, start=1):
        res = fol.translate(sent)
        print(f"\n[{idx}] ქართული:   {res['georgian']}")
        print(f"    სტრუქტურა: {res['structure']}")
        print(f"    FOL:       {res['fol_formula']}")

    print("\n" + "=" * 72)
    print("ეტაპი 4.2: G2P (გრაფემა-ფონემა), TTS სინთეზი, MFCC ანალიზი და ASR")
    print("=" * 72)
    g2p_tts = GeorgianG2PAndTTS()
    asr = AcousticAnalyzerAndASR()

    speech_words = ["კანონი", "სისტემა", "ალგორითმი", "სტუდენტი", "ენა"]
    templates = {}

    print("\n--- ა) G2P ტრანსკრიფცია + TTS (.wav) + MFCC ამოღება ---")
    for w in speech_words:
        phon = g2p_tts.grapheme_to_phoneme(w)
        wav_path = os.path.join(AUDIO_DIR, f"{w}.wav")
        g2p_tts.synthesize_wav(w, wav_path, noise_level=0.0)
        feat = asr.extract_mfcc(wav_path)
        templates[w] = feat["mean_mfcc_13"]
        print(f"  '{w}' -> IPA: {phon['ipa']} | მარცვლები: {phon['syllables']} | "
              f"ფრეიმები: {feat['num_frames']} | MFCC[0..3]: {feat['mean_mfcc_13'][:4]}")

    print("\n--- ბ) აკუსტიკური ASR ტესტირება (ხმაურიანი სიგნალის ამოცნობა MFCC-ით) ---")
    for w in speech_words:
        noisy_path = os.path.join(AUDIO_DIR, f"{w}_noisy.wav")
        g2p_tts.synthesize_wav(w, noisy_path, noise_level=0.03)
        test_feat = asr.extract_mfcc(noisy_path)
        pred, dist = asr.recognize_word(test_feat["mean_mfcc_13"], templates)
        status = "სწორია" if pred == w else "შეცდომა"
        print(f"  რეალური: '{w}' -> ASR ამოცნობილი: '{pred}' (მანძილი={dist}) [{status}]")

    print("\n" + "=" * 72)
    print("ეტაპი 4.3: ორმხრივი სემანტიკური მანქანური თარგმანი (KA <-> EN)")
    print("=" * 72)
    mt = SemanticMachineTranslator()

    print("\n--- ა) ქართული (SOV) -> ინგლისური (SVO) ---")
    ka_samples = [
        "მოსამართლემ გადაწყვეტილება მიიღო.",
        "ადვოკატმა მტკიცებულებები წარადგინა.",
        "სტუდენტმა ამოცანა ამოხსნა.",
        "პროგრამისტმა მოდული დაწერა.",
        "სისტემა შეცდომებს ასწორებს.",
        "კანონი უფლებებს იცავს.",
    ]
    for s in ka_samples:
        r = mt.translate_ka_to_en(s)
        print(f"  KA: {r['source']}")
        print(f"  EN: {r['translation']}  [{r['transfer']}]")

    print("\n--- ბ) ინგლისური (SVO) -> ქართული (SOV + FST ბრუნება) ---")
    en_samples = [
        "The judge made a decision.",
        "The student solved the problem.",
        "The system corrects errors.",
        "The law protects rights.",
    ]
    for s in en_samples:
        r = mt.translate_en_to_ka(s)
        print(f"  EN: {r['source']}")
        print(f"  KA: {r['translation']}  [{r['transfer']}]")