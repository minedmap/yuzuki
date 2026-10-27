"""<database>/<scene>/<judge> 스키마·직렬화·검증·이스케이프 (PLAN 2-3)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MOODS = ("기본", "흥미", "당황", "질투", "서운함", "애정", "불안", "신뢰")
INTENSITIES = (0, 1, 2, 3)
STAGES = ("처음", "친해짐", "친밀")
MODES = ("장난", "일상", "진지", "정보", "창작")
LENGTHS = ("short", "medium", "long")

DB_MAX_LINES = 8
DB_MAX_CHARS = 80

TAG_NAMES = ("database", "scene", "judge")
SPECIAL_TAG_TOKENS = tuple(t for n in TAG_NAMES for t in (f"<{n}>", f"</{n}>"))


class TagError(ValueError):
    pass


@dataclass(frozen=True)
class Scene:
    mood: str = "기본"
    intensity: int = 0
    stage: str = "처음"

    def __post_init__(self):
        if self.mood not in MOODS:
            raise TagError(f"mood={self.mood!r}")
        if self.intensity not in INTENSITIES:
            raise TagError(f"intensity={self.intensity!r}")
        if self.stage not in STAGES:
            raise TagError(f"stage={self.stage!r}")

    def serialize(self) -> str:
        return f"mood={self.mood} intensity={self.intensity} stage={self.stage}"

    @classmethod
    def parse(cls, s: str) -> "Scene":
        kv = _parse_kv(s, {"mood", "intensity", "stage"})
        try:
            kv["intensity"] = int(kv["intensity"])
        except ValueError as e:
            raise TagError(str(e)) from e
        return cls(**kv)


@dataclass(frozen=True)
class Judge:
    mode: str = "일상"
    length: str = "short"

    def __post_init__(self):
        if self.mode not in MODES:
            raise TagError(f"mode={self.mode!r}")
        if self.length not in LENGTHS:
            raise TagError(f"length={self.length!r}")

    def serialize(self) -> str:
        return f"mode={self.mode} length={self.length}"

    @classmethod
    def parse(cls, s: str) -> "Judge":
        return cls(**_parse_kv(s, {"mode", "length"}))


@dataclass(frozen=True)
class Database:
    lines: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        lines = tuple(self.lines)
        object.__setattr__(self, "lines", lines)
        if len(lines) > DB_MAX_LINES:
            raise TagError(f"database lines {len(lines)} > {DB_MAX_LINES}")
        for ln in lines:
            if "\n" in ln or not ln.strip():
                raise TagError(f"bad db line {ln!r}")
            if len(ln) > DB_MAX_CHARS:
                raise TagError(f"db line > {DB_MAX_CHARS} chars: {ln!r}")
            if escape_text(ln) != ln:
                raise TagError(f"db line contains reserved tag: {ln!r}")

    def serialize(self) -> str:
        return "\n".join(f"- {ln}" for ln in self.lines)

    @classmethod
    def parse(cls, s: str) -> "Database":
        if not s.strip():
            return cls(())
        out = []
        for ln in s.split("\n"):
            if not ln.startswith("- "):
                raise TagError(f"db line must start with '- ': {ln!r}")
            out.append(ln[2:])
        return cls(tuple(out))


@dataclass(frozen=True)
class Tags:
    """None 필드 = 빈 태그 (Stage 0 등)."""
    database: Database | None = None
    scene: Scene | None = None
    judge: Judge | None = None

    def render(self) -> str:
        db = self.database.serialize() if self.database else ""
        sc = self.scene.serialize() if self.scene else ""
        jd = self.judge.serialize() if self.judge else ""
        return (f"<database>{db}</database>\n"
                f"<scene>{sc}</scene>\n"
                f"<judge>{jd}</judge>\n")

    def to_dict(self) -> dict:
        return {"database": list(self.database.lines) if self.database else [],
                "scene": self.scene.serialize() if self.scene else "",
                "judge": self.judge.serialize() if self.judge else ""}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Tags":
        if not d:
            return cls()
        db = d.get("database")
        if isinstance(db, str):
            db = Database.parse(db)
        elif db is not None:
            db = Database(tuple(db))
        sc = d.get("scene")
        if isinstance(sc, str):
            sc = Scene.parse(sc) if sc else None
        elif isinstance(sc, dict):
            sc = Scene(**sc)
        jd = d.get("judge")
        if isinstance(jd, str):
            jd = Judge.parse(jd) if jd else None
        elif isinstance(jd, dict):
            jd = Judge(**jd)
        return cls(db, sc, jd)


def _parse_kv(s: str, keys: set[str]) -> dict:
    kv = {}
    for part in s.split():
        if "=" not in part:
            raise TagError(f"bad kv {part!r}")
        k, v = part.split("=", 1)
        if k not in keys or k in kv:
            raise TagError(f"bad key {k!r}")
        kv[k] = v
    if set(kv) != keys:
        raise TagError(f"missing keys {keys - set(kv)}")
    return kv


# 사용자/DB 텍스트에서 제거할 예약 문자열: 태그 6개, <rebirth>, ChatML/Qwen special(<|...|>), think 태그.
_RESERVED = re.compile(
    r"</?(?:database|scene|judge|rebirth|think)>|<\|[^|<>]{1,40}\|>",
    re.IGNORECASE,
)


def escape_text(text: str) -> str:
    """예약 태그 제거. 제거 후 재조합으로 태그가 생기는 경우까지 고정점 반복."""
    prev = None
    while prev != text:
        prev = text
        text = _RESERVED.sub("", text)
    return text
