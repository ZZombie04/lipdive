"""기본 연습 목록의 첫 24개를 재현하고 한글 자모와 입모양 변화의 분포를 센다."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lipdive import hangul as H

# 짧은 중단 지시, 방향 대조, 앱 이름, 입술 닫힘, 모음 전환, 지시가 아닌 문장도 넣는다.
SEED = ["멈춰", "그만", "크롬 열어 줘", "중지해", "위로 올려 줘", "아래로 내려 줘",
        "이거 복사해 줘", "메일 열어 줘", "창 닫아 줘", "이거 요약해 줘",
        "얘기할 때 잠깐 쉬어도 돼요", "웹 회의가 끝났어요", "이거 번역해 줘"]


def features(text):
    v = H.visemes(text)
    return ({n for n in H.encode(text) if n > H.SPACE},
            {v[i:i + 2] for i in range(len(v) - 1)},
            {v[i:i + 3] for i in range(len(v) - 2)})


def coverage(texts):
    return [set.union(*group) for group in zip(*map(features, texts))]


def starter(pool):
    """남은 짧은 지시 중 아직 배우지 않은 초·중성, 받침, 입모양 변화가 많은 문장을 차례로 고른다."""
    chosen = list(SEED)
    candidates = {s for s in pool if s.endswith("줘") and len(s.replace(" ", "")) <= 10}
    while len(chosen) < 24:
        used = coverage(chosen)

        def gain(text):
            ids, pairs, triples = (f - u for f, u in zip(features(text), used))
            score = sum(10 if n < H.JONG0 else 3 for n in ids) + 3 * len(pairs) + len(triples)
            return score / (6 + len(text.replace(" ", ""))), text

        chosen.append(max(candidates.difference(chosen), key=gain))
    return chosen


if __name__ == "__main__":
    pool = json.loads((ROOT / "commands.json").read_text("utf-8"))["practice"]
    short = starter(pool)
    print("\n".join(short))
    for group in (short, pool):
        ids, pairs, triples = coverage(group)
        missing = "".join(c for i, c in enumerate(H.CHO + H.JUNG, H.CHO0) if i not in ids)
        print(len(group), "문장 / 빠진 초·중성", missing or "없음", "/ 자모", len(ids),
              "/ 입모양 2개 연속", len(pairs), "/ 3개 연속", len(triples))
