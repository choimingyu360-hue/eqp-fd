"""명령행 진입점.

    python run.py demo              # 데모 DB 생성 (챔버 4개 × 1,400장, 모델 학습, 알람·인터락 처리)
    python run.py serve             # 웹 화면 http://127.0.0.1:5001
    python run.py evaluate [--quick]# 탐지 성능 평가 → docs/results.md, docs/images/
    python run.py dispatch --mes URL# outbox 이벤트를 MES로 전송
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="EQP FDC 2.0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--db", default="fdc.db")
    d.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("serve")
    s.add_argument("--db", default="fdc.db")
    s.add_argument("--port", type=int, default=5001)
    t = sub.add_parser("dispatch")
    t.add_argument("--db", default="fdc.db")
    t.add_argument("--mes", default="http://127.0.0.1:5000")
    t.add_argument("--every", type=float, default=2.0)
    e = sub.add_parser("evaluate")
    e.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.cmd == "demo":
        from fdc.demo import DEMO_USERS, build
        r = build(a.db, seed=a.seed)
        print(f"API 키(수집기용, 한 번만 표시): {r['api_key']}")
        print("로그인: " + ", ".join(f"{u}/{pw}" for u, pw in DEMO_USERS.values()))
    elif a.cmd == "serve":
        from web.app import create_app
        create_app(a.db).run(host="127.0.0.1", port=a.port)
    elif a.cmd == "dispatch":
        import time
        from fdc.mes_client import MESClient
        from fdc.service import FDCService
        svc, client = FDCService(a.db), MESClient(a.mes)
        print(f"outbox → {a.mes} ({a.every}초마다, Ctrl+C로 종료)")
        while True:
            n = svc.dispatch_outbox(client)
            if n:
                print(f"  {n}건 전송")
            time.sleep(a.every)
    else:
        cmd = [sys.executable, str(Path(__file__).parent / "experiments" / "evaluate.py")]
        raise SystemExit(subprocess.call(cmd + (["--quick"] if a.quick else [])))


if __name__ == "__main__":
    main()
