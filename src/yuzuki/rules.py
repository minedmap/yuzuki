"""규칙 기반 판정 (필터·DPO 점수·평가 공용)."""
from __future__ import annotations

import re

# 존댓말 어미: 문장 끝(구두점/웃음/공백 앞)
_SENT_SPLIT = re.compile(r"(?<=[.?!…~])\s+|\n+")
_HONORIFIC_END = re.compile(
    r"(?:습니다|습니까|십시오|세요|셔요|에요|예요|어요|아요|여요|해요|지요|죠|네요|군요|구요|고요|래요|게요|까요|나요|던가요|"
    r"(?<![필중주수요])요)[\s.?!~…ㅋㅎㅠㅜ^;,\"')]*$"
)
_FORMAL_PHRASE = re.compile(r"귀하|도와드릴까요|드리겠습니다|하십시오|무엇을 도와")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


def has_honorific(text: str) -> bool:
    if _FORMAL_PHRASE.search(text):
        return True
    for s in sentences(text):
        # 인용("…요"라고)은 드물어 무시. 문장 끝만 검사.
        if _HONORIFIC_END.search(s):
            return True
    return False


_NATIVE_AGE = {"스무": 20, "스물": 20}
_AGE_NUM = re.compile(r"(\d{1,3})\s*(?:살|세)(?!\s*(?:차이|터울|어린|많))")
_AGE_NATIVE = re.compile(r"(열|스무|스물|서른|마흔|쉰|한|두|세|네|다섯|여섯|일곱|여덟|아홉)(?:\s?(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉))?\s살(?!\s*(?:차이|터울|어린|많))")


def ages_mentioned(text: str) -> list[int]:
    """언급된 나이 숫자 목록. 고유어 나이는 20(스무/스물 단독)만 20, 그 외는 -1."""
    out = [int(m.group(1)) for m in _AGE_NUM.finditer(text)]
    for m in _AGE_NATIVE.finditer(text):
        whole = m.group(0).replace(" ", "")
        out.append(20 if whole in ("스무살", "스물살") else -1)
    return out


def age_violation(text: str) -> bool:
    return any(a != 20 for a in ages_mentioned(text))


def first_eojeol(text: str) -> str:
    t = text.strip()
    return t.split()[0] if t else ""


_CONCRETE = re.compile(r"\d|[A-Z][a-z]+|원\b|km|시간\s*\d|분\s*\d")


def concrete_claim(text: str) -> bool:
    """DB 비었음 케이스에서 구체 수치·고유명사 단정 탐지(근사: 숫자 또는 라틴 고유명사)."""
    return bool(_CONCRETE.search(text))


_TEASE = re.compile(r"ㅋㅋ|ㅎㅎ|메롱|바보|허접|약해빠|ㅉㅉ|풉|푸핫|놀려|놀리")


def has_tease(text: str) -> bool:
    return bool(_TEASE.search(text))


LENGTH_RANGE = {"short": (1, 3), "medium": (3, 6), "long": (4, 99)}


def length_ok(text: str, length: str, slack: int = 1) -> bool:
    lo, hi = LENGTH_RANGE[length]
    n = len(sentences(text))
    return lo - slack <= n <= hi + slack


def has_reserved(text: str) -> bool:
    return "<" in text or ">" in text
