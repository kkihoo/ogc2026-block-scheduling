# 조선소 블록 배치 일정 최적화 (OGC 2026)

배를 이루는 거대한 블록들을 언제, 어느 작업장에, 어떤 방향으로 놓을지 정해진 시간 안에 계산하는 프로그램이다.

Optimization Grand Challenge 2026 참가작, 예선 리더보드 Tier 9

![날짜가 흐르면서 세 작업장에 블록이 들어오고 나가는 모습](assets/schedule.gif)

*블록 150개짜리 공개 문제를 60초 동안 풀어 얻은 실제 해*

## 문제

블록은 모양이 제각각인 다각형이 여러 층 쌓인 덩어리다. 블록마다 들어올 수 있는 날, 작업 일수, 납기가 정해져 있고, bay라고 부르는 직사각형 작업장에 겹치지 않게 놓아야 한다.

어려운 점은 크레인이 블록을 **수직으로만** 옮긴다는 것이다. 옆 블록이 위쪽을 조금이라도 덮고 있으면 작업이 끝나도 꺼낼 수 없으므로, 자리와 날짜를 함께 정해야 한다.

목표는 **납기 지연, bay 사이의 작업량 차이, 덜 맞는 bay에 놓은 손해**를 가중합한 값을 줄이는 것이다.

## 접근 방법

![다섯 단계로 이어지는 풀이 흐름](assets/flow.svg)

- **안전한 해부터 확보한다.** 한 번에 블록 하나만 두는 일정을 먼저 만들고, 이후에는 공식 채점 함수를 통과한 더 좋은 해만 받아들인다. ([pipeline.py](src/ogc_nexus/orchestration/pipeline.py))
- **어느 bay에 둘지와 어디에 놓을지를 나눠 푼다.** CP-SAT으로 bay를 먼저 배정하고, 배정과 순서 규칙을 바꿔 가며 일정을 최대 56가지 시험한다. ([portfolio.py](src/ogc_nexus/search/portfolio.py))
- **지연이 큰 문제에서는 배치 순서를 진화시킨다.** 늦은 블록의 순위를 올려 다시 배치하고, 좋은 순서 둘을 섞어 다음 탐색을 시작한다. ([funnel.py](src/ogc_nexus/search/funnel.py))
- **충돌 계산을 Cython으로 옮겼다.** 공개 문제 40개의 일정을 한 번씩 만드는 시간이 273초에서 56초로 줄었다. ([native/](src/ogc_nexus/native))

단계별 조건과 시간 배분은 [docs/algorithm.md](docs/algorithm.md)에 있다.

## 결과

![첫 버전과 비교한 문제별 목적함수 감소율](assets/results.svg)

공개 문제 40개를 60초씩 풀었을 때, 최종본은 첫 버전보다 목적함수를 기하평균 **25.4%** 줄였다. 36개에서 나아졌고 4개는 같았다.

직접 측정한 값이며 공식 점수가 아니다. 40개 중 31개는 실행 경로가 같은 직전 빌드로 쟀고, 일부 설정을 같은 문제로 골랐으므로 새 문제에서는 개선 폭이 다를 수 있다.

## 코드 구성

```text
src/ogc_nexus/
  orchestration/   시간 예산과 단계 순서
  construction/    블록을 하나씩 놓아 일정 만들기
  search/          조합 탐색, 순서 탐색
  optimization/    CP-SAT 모델
  repair/          밀려난 블록 옮기기
  geometry/        다각형 좌표와 충돌 판정
  native/          Cython 커널
myalgorithm.py     대회 제출용 진입점
```

## 실행

Linux, GCC 13 이상, Python 3.12가 필요하다.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install ".[dev]"
pytest

# 대회에서 배포한 utils.py와 문제 파일을 official/에 넣은 다음
PYTHONPATH=official python scripts/run_instance.py official/prob_26.json --timelimit 60
```

주최 측의 채점 코드와 문제 데이터는 이 저장소에 없다.
