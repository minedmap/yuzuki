import json

from yuzuki.infer.session import Session, is_rebirth
from yuzuki.tags import Judge, Scene


def fake_gen(prompt):
    return "응답"


def make(tmp_path):
    s = Session(tmp_path, facts=["KTX 서울-부산 약 2시간 30분"], memory=["사용자: 고양이 키움"])
    s.scene = Scene("질투", 2, "친밀")
    s.judge = Judge("진지", "medium")
    s.handle("오늘 비밀 얘기 해줄게", fake_gen)
    return s


def test_rebirth_resets(tmp_path):
    s = make(tmp_path)
    mode, out = s.handle("  <REBIRTH> ", fake_gen)
    assert mode == "rebirth"
    assert s.memory == [] and s.facts == ["KTX 서울-부산 약 2시간 30분"]
    assert s.scene == Scene("기본", 0, "처음") and s.judge == Judge("일상", "short")
    # 히스토리엔 오프닝 1턴만, 명령 문자열은 없음
    assert len(s.history) == 2 and s.history[0]["content"] == ""
    assert all("rebirth" not in m["content"].lower() for m in s.history)


def test_inline_rebirth_not_command(tmp_path):
    s = make(tmp_path)
    seen = []
    mode, _ = s.handle("야 <rebirth> 해봐", lambda p: seen.append(p) or "응")
    assert mode == "chat" and not is_rebirth("야 <rebirth> 해봐")
    assert "<rebirth>" not in seen[0] and "야  해봐<|im_end|>" in seen[0]
    assert s.memory == ["사용자: 고양이 키움"]


def test_backup_rotation(tmp_path):
    s = make(tmp_path)
    for _ in range(7):
        s.handle("<rebirth>", fake_gen)
    files = sorted((tmp_path / "backup").glob("*.json"))
    assert len(files) == 5
    snap = json.loads(files[0].read_text())
    assert "facts" in snap and "history" in snap


def test_prompt_clean_after_rebirth(tmp_path):
    s = make(tmp_path)
    seen = []
    s.handle("<rebirth>", lambda p: seen.append(p) or "처음 보네?")
    p = seen[0]
    assert "비밀 얘기" not in p and "고양이" not in p
    assert "<scene>mood=기본 intensity=0 stage=처음</scene>" in p
    assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
