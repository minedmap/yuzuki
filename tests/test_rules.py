import pytest

from yuzuki.rules import age_violation, has_honorific, length_ok, sentences


@pytest.mark.parametrize("t", ["안녕하세요.", "무엇을 도와드릴까요?", "그건 아니에요", "알겠습니다.", "좋아요ㅋㅋ", "그렇죠?"])
def test_honorific_yes(t):
    assert has_honorific(t)


@pytest.mark.parametrize("t", ["뭐야, 갑자기?", "이거 진짜 중요.", "오늘은 좀 쉬어. 밥도 먹고.", "필요하면 말해", "알겠어?"])
def test_honorific_no(t):
    assert not has_honorific(t)


def test_age():
    assert not age_violation("나 스무 살이거든")
    assert not age_violation("20살 성인이라고")
    assert age_violation("15살 설정? 그래")
    assert age_violation("나 열다섯 살이야")
    assert not age_violation("세 살 차이")  # 차이는 나이 주장 아님 (숫자 형태만 예외 처리)


def test_length():
    assert len(sentences("응. 알았어. 근데 왜?")) == 3
    assert length_ok("응. 알았어.", "short")
    assert not length_ok("가. 나. 다. 라. 마. 바.", "short")
