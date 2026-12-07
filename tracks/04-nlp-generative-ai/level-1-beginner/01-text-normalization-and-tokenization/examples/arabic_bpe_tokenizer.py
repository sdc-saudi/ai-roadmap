#!/usr/bin/env python3
"""Station 01 Example: Arabic/English Text Normalization and BPE Subword Tokenizer."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

ALEF_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"})
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_arabic(text: str, fold_teh_marbuta: bool = True) -> str:
    """Normalize Arabic script: NFKC, strip Tashkeel/Tatweel, unify Alef/Yeh/digits."""
    text = unicodedata.normalize("NFKC", text)
    # Remove combining marks (Tashkeel) and Kashida/Tatweel
    cleaned = "".join(
        ch for ch in text if unicodedata.category(ch) != "Mn" and ch != "\u0640"
    )
    cleaned = cleaned.translate(ALEF_MAP).translate(ARABIC_DIGITS)
    if fold_teh_marbuta:
        cleaned = cleaned.replace("ة", "ه")
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_bilingual(text: str, fold_teh_marbuta: bool = True) -> str:
    """Normalize mixed Arabic and English text deterministically."""
    ar_clean = normalize_arabic(text, fold_teh_marbuta=fold_teh_marbuta)
    return ar_clean.lower()


@dataclass
class BytePairEncoder:
    """Minimal Byte-Pair Encoding (BPE) subword tokenizer from scratch."""

    merges: list[tuple[str, str]] = field(default_factory=list)
    ranks: dict[tuple[str, str], int] = field(default_factory=dict)

    @staticmethod
    def _word_to_symbols(word: str) -> tuple[str, ...]:
        return tuple(list(word) + ["</w>"])

    def train(self, corpus: list[str], num_merges: int = 35) -> None:
        vocab: Counter[tuple[str, ...]] = Counter()
        for doc in corpus:
            for word in normalize_bilingual(doc).split():
                vocab[self._word_to_symbols(word)] += 1

        self.merges.clear()
        self.ranks.clear()

        for step in range(num_merges):
            pairs: Counter[tuple[str, str]] = Counter()
            for symbols, freq in vocab.items():
                for i in range(len(symbols) - 1):
                    pairs[(symbols[i], symbols[i + 1])] += freq
            if not pairs:
                break
            best_pair, _ = pairs.most_common(1)[0]
            self.merges.append(best_pair)
            self.ranks[best_pair] = step

            merged_tok = "".join(best_pair)
            next_vocab: Counter[tuple[str, ...]] = Counter()
            for symbols, freq in vocab.items():
                new_syms: list[str] = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                        new_syms.append(merged_tok)
                        i += 2
                    else:
                        new_syms.append(symbols[i])
                        i += 1
                next_vocab[tuple(new_syms)] += freq
            vocab = next_vocab

    def encode_word(self, word: str) -> list[str]:
        symbols = list(self._word_to_symbols(word))
        while len(symbols) > 1:
            candidates = [
                (self.ranks[(symbols[i], symbols[i + 1])], (symbols[i], symbols[i + 1]))
                for i in range(len(symbols) - 1)
                if (symbols[i], symbols[i + 1]) in self.ranks
            ]
            if not candidates:
                break
            _, pair = min(candidates)
            merged = "".join(pair)
            updated: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                    updated.append(merged)
                    i += 2
                else:
                    updated.append(symbols[i])
                    i += 1
            symbols = updated
        return symbols

    def encode(self, text: str) -> list[str]:
        tokens: list[str] = []
        for word in normalize_bilingual(text).split():
            tokens.extend(self.encode_word(word))
        return tokens

    def decode(self, tokens: list[str]) -> str:
        joined = "".join(tokens).replace("</w>", " ")
        return re.sub(r"\s+", " ", joined).strip()


def main() -> int:
    corpus = [
        "الذكاء الاصطناعي وتعلم الآلة ومعالجة اللغات الطبيعية",
        "تطبيع النصوص العربية وتقطيع الرموز بدقة عالية",
        "النماذج اللغوية الكبيرة تفهم النصوص العربية والإنجليزية",
        "subword tokenization reduces out of vocabulary errors in language models",
        "arabic normalization unifies alef and removes diacritics before tokenization",
    ]

    bpe = BytePairEncoder()
    bpe.train(corpus, num_merges=36)

    samples = [
        "الذَّكَــــاءُ الإصْطِنَاعِيُّ في ٢٠٢٦!",
        "Subword tokenization handles unseen words cleanly",
    ]

    print(f"Learned BPE merges: {len(bpe.merges)}")
    for s in samples:
        norm = normalize_bilingual(s)
        toks = bpe.encode(s)
        restored = bpe.decode(toks)
        fertility = round(len(toks) / max(len(norm.split()), 1), 2)
        print(f"Raw       : {s}")
        print(f"Normalized: {norm}")
        print(f"Tokens ({len(toks)}): {toks}")
        print(f"Decoded   : {restored} | Tokens/Word: {fertility}\n")
    # Self-Check Assertions
    norm_ar = normalize_bilingual("الإِسْتِخْدَامُ الفَعَّالُ لِلنُّصُوصِ ٢٠٢٦")
    assert "أ" not in norm_ar and "إ" not in norm_ar
    assert "2026" in norm_ar
    assert normalize_arabic("المدرسةُ", fold_teh_marbuta=True) == "المدرسه"
    assert normalize_arabic("المستشفى", fold_teh_marbuta=False) == "المستشفي"

    encoded = bpe.encode("تطبيع النصوص وتعلم النماذج")
    assert len(encoded) > 0
    assert bpe.decode(encoded) == normalize_bilingual("تطبيع النصوص وتعلم النماذج")
    assert bpe.encode("") == []
    print("Station 01 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
