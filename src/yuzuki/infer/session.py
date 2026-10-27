"""세션 상태 관리 + <rebirth> 처리 (PLAN 4장).

기억 DB(memory)와 사실 DB(facts)는 저장소 분리, <database> 렌더링 시에만 합친다.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..tags import DB_MAX_CHARS, DB_MAX_LINES, Database, Judge, Scene, Tags, escape_text
from ..template import render

REBIRTH = re.compile(r"<rebirth>", re.IGNORECASE)
INIT_SCENE = Scene("기본", 0, "처음")
INIT_JUDGE = Judge("일상", "short")
BACKUP_KEEP = 5


def is_rebirth(user_input: str) -> bool:
    return REBIRTH.fullmatch(user_input.strip()) is not None


@dataclass
class Session:
    session_dir: Path
    facts: list[str] = field(default_factory=list)       # 사실 DB (유지)
    memory: list[str] = field(default_factory=list)      # 기억 DB (초기화)
    history: list[dict] = field(default_factory=list)    # user/assistant 메시지 (user는 tags 포함)
    scene: Scene = INIT_SCENE
    judge: Judge = INIT_JUDGE
    window_turns: int = 6

    # ---------- 상태 직렬화 ----------
    def snapshot(self) -> dict:
        return {"facts": self.facts, "memory": self.memory, "history": self.history,
                "scene": self.scene.serialize(), "judge": self.judge.serialize()}

    def backup(self) -> Path:
        d = self.session_dir / "backup"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**9:09d}.json"
        p.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=1))
        files = sorted(d.glob("*.json"))
        for old in files[:-BACKUP_KEEP]:
            old.unlink()
        return p

    # ---------- DB ----------
    def database(self, query: str = "") -> Database:
        """기억 우선 + 사실. 8줄 제한. (검색은 단순 키워드 겹침 점수; 외부 시스템 대역)"""
        def score(line):
            return sum(1 for w in set(query.split()) if len(w) > 1 and w in line)
        mem = self.memory[-4:]
        facts = sorted(self.facts, key=score, reverse=True) if query else []
        facts = [f for f in facts if score(f) > 0]
        lines = [escape_text(l)[:DB_MAX_CHARS] for l in (mem + facts)][:DB_MAX_LINES]
        return Database(tuple(l for l in lines if l.strip()))

    # ---------- 렌더링 ----------
    def build_prompt(self, user_text: str) -> str:
        user_text = escape_text(user_text)
        hist = self.history[-2 * self.window_turns:]
        msgs = hist + [{"role": "user", "content": user_text,
                        "tags": Tags(self.database(user_text), self.scene, self.judge)}]
        return render(msgs, add_generation_prompt=True).text

    def commit(self, user_text: str, reply: str):
        user_text = escape_text(user_text)
        self.history.append({"role": "user", "content": user_text,
                             "tags": Tags(self.database(user_text), self.scene, self.judge).to_dict()})
        self.history.append({"role": "assistant", "content": escape_text(reply)})

    # ---------- rebirth ----------
    def rebirth(self) -> Path:
        p = self.backup()
        self.history = []
        self.memory = []
        self.scene = INIT_SCENE
        self.judge = INIT_JUDGE
        return p

    def handle(self, user_input: str, generate) -> tuple[str, str | None]:
        """generate(prompt)->str. 반환 (모드, 응답). <rebirth>면 ('rebirth', 오프닝)."""
        if is_rebirth(user_input):
            self.rebirth()
            opening = generate(self.build_prompt(""))
            # 오프닝은 히스토리에 '빈 user + assistant'로 남겨 맥락 유지 (명령 자체는 남기지 않음)
            self.commit("", opening)
            return "rebirth", opening
        text = escape_text(user_input)
        reply = generate(self.build_prompt(text))
        self.commit(text, reply)
        return "chat", reply
