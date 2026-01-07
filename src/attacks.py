from __future__ import annotations

import difflib
import math
import re
from typing import Iterable, List, Optional, Tuple

import numpy as np

SYNONYMS = {
    "验证码": ["校验码", "验证数字", "安全码"],
    "银行卡": ["银行卡片", "账户卡", "银行卡号"],
    "转账": ["汇款", "打款", "转款"],
    "链接": ["网址", "入口", "链接地址"],
    "客服": ["服务专员", "客服人员", "热线专员"],
    "账户": ["账号", "账户信息", "账户资料"],
    "安全": ["保障", "稳妥", "安全性"],
}


def _try_import_jieba():
    try:
        import jieba

        return jieba
    except Exception:
        return None


def _try_import_posseg():
    try:
        from jieba import posseg

        return posseg
    except Exception:
        return None


def _is_punct(token: str) -> bool:
    return bool(re.fullmatch(r"[\s\W]+", token, flags=re.UNICODE))


def tokenize(text: str) -> List[str]:
    jieba = _try_import_jieba()
    if jieba is None:
        return list(text)
    return list(jieba.cut(text))


def _replace_once(text: str, old: str, new: str) -> str:
    idx = text.find(old)
    if idx < 0:
        return text
    return text[:idx] + new + text[idx + len(old) :]


def _get_positive_index(model) -> int:
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = getattr(model.named_steps.get("clf"), "classes_", None)
    if classes is None:
        return 1
    if 1 in classes:
        return list(classes).index(1)
    return min(1, len(classes) - 1)


def predict_positive_prob(model, text: str) -> float:
    idx = _get_positive_index(model)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        return float(probs[idx])
    if hasattr(model, "decision_function"):
        score = model.decision_function([text])[0]
        if isinstance(score, (list, np.ndarray)):
            score = score[idx]
        return float(1 / (1 + math.exp(-score)))
    return float(model.predict([text])[0])


def word_importance(
    model,
    text: str,
    max_tokens: int = 60,
) -> List[Tuple[str, float]]:
    tokens = tokenize(text)[:max_tokens]
    base_prob = predict_positive_prob(model, text)
    results = []
    for i, token in enumerate(tokens):
        if not token.strip() or _is_punct(token):
            continue
        candidate = "".join(tokens[:i] + tokens[i + 1 :])
        prob = predict_positive_prob(model, candidate)
        importance = base_prob - prob
        results.append((token, importance))
    results.sort(key=lambda x: x[1], reverse=True)
    return results


class MLMRewriter:
    def __init__(self, model_name: str = "bert-base-chinese", top_k: int = 8):
        self.available = False
        self.top_k = top_k
        self.model_name = model_name
        try:
            from transformers import AutoModelForMaskedLM, AutoTokenizer, pipeline

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForMaskedLM.from_pretrained(model_name)
            self.mask_token = tokenizer.mask_token
            self.pipe = pipeline("fill-mask", model=model, tokenizer=tokenizer)
            self.available = True
        except Exception:
            self.pipe = None
            self.mask_token = "[MASK]"

    def candidates(self, text: str, token: str) -> List[str]:
        if not self.available or self.pipe is None:
            return SYNONYMS.get(token, [])
        masked = _replace_once(text, token, self.mask_token)
        if self.mask_token not in masked:
            return []
        results = self.pipe(masked, top_k=self.top_k)
        return [r["token_str"].strip() for r in results if r.get("token_str")]


def _pos_of_token(token: str) -> Optional[str]:
    posseg = _try_import_posseg()
    if posseg is None:
        return None
    words = list(posseg.cut(token))
    if not words:
        return None
    return words[0].flag


def _same_pos(token: str, candidate: str) -> bool:
    pos_a = _pos_of_token(token)
    pos_b = _pos_of_token(candidate)
    if pos_a is None or pos_b is None:
        return True
    return pos_a == pos_b


def word_level_attack(
    model,
    text: str,
    top_n: int = 3,
    min_similarity: float = 0.6,
    mlm: Optional[MLMRewriter] = None,
) -> str:
    if not text.strip():
        return text
    if mlm is None:
        mlm = MLMRewriter()
    ranked = word_importance(model, text)
    if not ranked:
        return text
    new_text = text
    for token, _score in ranked[:top_n]:
        candidates = mlm.candidates(new_text, token)
        if not candidates:
            candidates = SYNONYMS.get(token, [])
        best_text = None
        best_prob = predict_positive_prob(model, new_text)
        for cand in candidates:
            if not cand or cand == token or not _same_pos(token, cand):
                continue
            replaced = _replace_once(new_text, token, cand)
            if replaced == new_text:
                continue
            sim = difflib.SequenceMatcher(None, new_text, replaced).ratio()
            if sim < min_similarity:
                continue
            prob = predict_positive_prob(model, replaced)
            if prob < best_prob:
                best_prob = prob
                best_text = replaced
        if best_text is not None:
            new_text = best_text
    return new_text


def sentence_soften(text: str) -> str:
    if not text.strip():
        return text
    replacements = {
        "必须": "建议",
        "立刻": "尽快",
        "马上": "尽快",
        "现在": "近期",
        "请点击": "请问您是否可以点击",
        "请打开": "请问您是否可以打开",
        "请提供": "方便的话请提供",
        "务必": "尽量",
    }
    softened = text
    for src, dst in replacements.items():
        softened = softened.replace(src, dst)
    if "麻烦您" not in softened:
        softened = "麻烦您方便的话，" + softened
    if "如有疑问" not in softened:
        softened = softened + " 如有疑问可以随时咨询。"
    return softened


def hybrid_attack(
    model,
    text: str,
    top_n: int = 3,
    min_similarity: float = 0.6,
    mlm: Optional[MLMRewriter] = None,
) -> str:
    text = word_level_attack(
        model,
        text,
        top_n=top_n,
        min_similarity=min_similarity,
        mlm=mlm,
    )
    return sentence_soften(text)


def rewrite_texts(
    model,
    texts: Iterable[str],
    mode: str = "hybrid",
    top_n: int = 3,
    min_similarity: float = 0.6,
    mlm: Optional[MLMRewriter] = None,
) -> List[str]:
    rewritten = []
    for text in texts:
        if mode == "word":
            rewritten.append(
                word_level_attack(
                    model,
                    text,
                    top_n=top_n,
                    min_similarity=min_similarity,
                    mlm=mlm,
                )
            )
        elif mode == "sentence":
            rewritten.append(sentence_soften(text))
        elif mode == "hybrid":
            rewritten.append(
                hybrid_attack(
                    model,
                    text,
                    top_n=top_n,
                    min_similarity=min_similarity,
                    mlm=mlm,
                )
            )
        else:
            rewritten.append(text)
    return rewritten
