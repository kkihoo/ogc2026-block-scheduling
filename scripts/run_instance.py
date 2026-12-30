"""instance 하나를 풀고 공식 채점 결과와 해의 해시를 출력한다."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from utils import check_feasibility

from ogc_nexus.api import algorithm, last_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path, help="대회 instance JSON")
    parser.add_argument("--timelimit", type=float, default=60.0, help="초")
    parser.add_argument("--save", type=Path, help="해를 저장할 JSON 경로")
    args = parser.parse_args()

    problem = json.loads(args.instance.read_text(encoding="utf-8"))
    started = time.monotonic()
    solution = algorithm(problem, args.timelimit)
    elapsed = time.monotonic() - started

    text = json.dumps(solution, sort_keys=True, separators=(",", ":"))
    if args.save:
        args.save.write_text(text, encoding="utf-8")
    result = check_feasibility(problem, solution)
    print(
        json.dumps(
            {
                "instance": args.instance.name,
                "seconds": round(elapsed, 2),
                "feasible": result.get("feasible"),
                "objective": result.get("objective"),
                "solution_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "report": last_report(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
