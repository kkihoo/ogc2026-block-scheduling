"""조선소 블록 배치 일정을 만드는 OGC 2026 solver.

진입점은 ``ogc_nexus.api.algorithm``이다. 이 파일에서 바로 import하지 않는 이유는
주최 측 ``utils.py`` 없이도 Cython 커널만 따로 시험할 수 있게 하기 위해서다.
"""
