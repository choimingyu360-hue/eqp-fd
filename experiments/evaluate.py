"""탐지 성능 평가 실험 → docs/results.json, docs/results.md, docs/images/*.png

1. 방법 7종 비교: 오경보율, 이상 유형별 웨이퍼 재현율 (시드 5개 평균)
2. 인터락 규칙 성능: 정상 1,000장당 오인터락, 이상 구간 포착률, 유형별 탐지 지연
3. 시즈닝 보정 효과: 학습 구간 길이(150장/600장) × 보정 유무
4. 원인 진단 정확도: 기여도 1위/2위 센서가 정답 센서인 비율
5. 특징 설계 비교: 처음 쓴 99개 특징 vs 최종 29개 특징
6. 관리도 구현 검증: ARL 모의실험 vs 교과서 값

    python experiments/evaluate.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdc import evaluation as E  # noqa: E402
from fdc.model import PCAModel  # noqa: E402
from fdc.sim import FAULTS, PM_EVERY, SENSORS, STEPS, generate  # noqa: E402
from fdc.spc import CUSUM, EWMA, TEXTBOOK_ARL, Shewhart, arl  # noqa: E402

FAULT_KO = {"LEAK": "진공 누설", "RF_MATCH": "RF 정합 열화", "MFC_DRIFT": "MFC 드리프트",
            "TEMP_BIAS": "온도 센서 편차", "ARC": "아킹", "ENDPOINT": "종말점 지연"}


def extract_full(trace, step_index):
    """처음 버전의 99개 특징: 단계 × 센서 × (평균, 표준편차, 최댓값, 기울기) + 단계 길이."""
    out, durs = [], []
    for k in range(len(STEPS)):
        idx = np.flatnonzero(step_index == k)
        durs.append(len(idx))
        seg = trace[idx[2:]]
        t = np.arange(len(seg)) - (len(seg) - 1) / 2
        mean = seg.mean(axis=0)
        slope = (t[:, None] * (seg - mean)).sum(axis=0) / (t ** 2).sum()
        out.append(np.stack([mean, seg.std(axis=0), seg.max(axis=0), slope], axis=1).reshape(-1))
    return np.concatenate(out + [np.array(durs, float)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = [1, 2] if args.quick else [1, 2, 3, 4, 5]
    t0 = time.time()
    img = ROOT / "docs" / "images"
    img.mkdir(parents=True, exist_ok=True)

    agg = {m: {"far": [], "recall": {f: [] for f in FAULTS}} for m in E.METHODS}
    inter = {m: {"false": [], "caught": [], "delay": {f: [] for f in FAULTS}} for m in ["Shewhart", "PCA", "PCA+보정", "하이브리드"]}
    comp = {(n, c): {"far": [], "recall": [], "rf": []} for n in (150, 600) for c in (False, True)}
    diag = {f: {"n": 0, "top1": 0, "top2": 0} for f in FAULTS}
    feat_cmp = {name: {"far": [], "leak": [], "recall": []} for name in ("99개 (초기)", "29개 (최종)")}
    pm_far = {"정적(150장 학습)": np.zeros((6, 2)), "보정(150장 학습)": np.zeros((6, 2))}
    timeline = None
    for seed in seeds:
        wafers = generate(seed=seed)
        chambers = E.split_by_chamber(wafers)
        for m in E.METHODS:
            lv = [E.run_levels(m, c) for c in chambers]
            r = E.score_alarms(chambers, [x > 0 for x in lv])
            agg[m]["far"].append(r["far"])
            for f in FAULTS:
                agg[m]["recall"][f].append(r["recall"][f])
            if m in inter:
                il = E.score_interlock(chambers, lv)
                inter[m]["false"].append(il["false_per_1000"])
                inter[m]["caught"].append(il["caught"] / il["episodes"])
                for f in FAULTS:
                    if il["delay"][f] is not None:
                        inter[m]["delay"][f].append(il["delay"][f])
        for (n, c), d in comp.items():
            hits_n = tot_n = hits_f = tot_f = hits_rf = tot_rf = 0
            for cd in chambers:
                mdl = PCAModel(compensate=c).fit(cd.X[:n], cd.since_pm[:n])
                sc = mdl.score(cd.X[600:], cd.since_pm[600:])
                a = mdl.alarm_level(sc["t2"], sc["spe"]) > 0
                f = cd.fault[600:]
                hits_n += a[f == ""].sum(); tot_n += (f == "").sum()
                hits_f += a[f != ""].sum(); tot_f += (f != "").sum()
                hits_rf += a[f == "RF_MATCH"].sum(); tot_rf += (f == "RF_MATCH").sum()
                if n == 150:
                    key = "보정(150장 학습)" if c else "정적(150장 학습)"
                    b = np.minimum(cd.since_pm[600:] // (PM_EVERY // 6), 5)
                    for k in range(6):
                        sel = (b == k) & (f == "")
                        pm_far[key][k] += [a[sel].sum(), sel.sum()]
            d["far"].append(hits_n / tot_n); d["recall"].append(hits_f / tot_f); d["rf"].append(hits_rf / tot_rf)
        dg = E.diagnosis(chambers)
        for f in FAULTS:
            for k in ("n", "top1", "top2"):
                diag[f][k] += dg[f][k]
        Xfull = np.vstack([extract_full(w.trace, w.step_index) for w in wafers])
        for name, X in (("99개 (초기)", Xfull), ("29개 (최종)", None)):
            chs = E.split_by_chamber(wafers, X) if X is not None else chambers
            al = []
            for cd in chs:
                mdl = PCAModel(var_target=0.90, max_pc=25) if X is not None else PCAModel()
                mdl.fit(cd.X[:600], cd.since_pm[:600])
                sc = mdl.score(cd.X[600:], cd.since_pm[600:])
                al.append(mdl.alarm_level(sc["t2"], sc["spe"]) > 0)
            r = E.score_alarms(chs, al)
            feat_cmp[name]["far"].append(r["far"])
            feat_cmp[name]["leak"].append(r["recall"]["LEAK"])
            feat_cmp[name]["recall"].append(np.mean(list(r["recall"].values())))
        if seed == seeds[0]:
            cd = chambers[0]
            mdl = PCAModel().fit(cd.X[:600], cd.since_pm[:600])
            sc = mdl.score(cd.X, cd.since_pm)
            timeline = (cd, mdl, sc)

    arl_rows = []
    for chart in (Shewhart(), EWMA(exact=False), CUSUM()):
        row = {"chart": chart.name}
        for d in (0.0, 0.5, 1.0, 1.5, 2.0):
            row[str(d)] = (round(arl(chart, d, runs=4000 if not args.quick else 1500, seed=3), 1),
                           TEXTBOOK_ARL[chart.name][d])
        arl_rows.append(row)
    ew_exact = {str(d): round(arl(EWMA(), d, runs=4000 if not args.quick else 1500, seed=3), 1) for d in (0.5, 1.0, 2.0)}

    pct = lambda v: f"{100 * np.mean(v):.1f}%"
    methods = [{"method": m, "far": pct(a["far"]), "recall": {f: pct(a["recall"][f]) for f in FAULTS},
                "_raw": {f: float(np.mean(a["recall"][f])) for f in FAULTS}, "_far": float(np.mean(a["far"]))}
               for m, a in agg.items()]
    interlock_rows = [{"method": m, "false_per_1000": round(float(np.mean(v["false"])), 1),
                       "caught": pct(v["caught"]),
                       "delay": {f: (round(float(np.median(v["delay"][f])), 1) if v["delay"][f] else None) for f in FAULTS}}
                      for m, v in inter.items()]
    comp_rows = [{"train": n, "compensate": c, "far": pct(d["far"]), "recall": pct(d["recall"]), "rf": pct(d["rf"])}
                 for (n, c), d in comp.items()]
    diag_rows = {f: {"n": v["n"], "top1": round(v["top1"] / max(v["n"], 1), 3), "top2": round(v["top2"] / max(v["n"], 1), 3)}
                 for f, v in diag.items()}
    feat_rows = [{"features": k, "far": pct(v["far"]), "leak": pct(v["leak"]), "recall": pct(v["recall"])}
                 for k, v in feat_cmp.items()]
    images = charts(img, methods, timeline, pm_far, arl_rows)
    n_fault = len(seeds) * 4 * 6 * 40
    data = {"meta": {"seeds": len(seeds), "fault_wafers": n_fault, "normal_wafers": len(seeds) * 4 * 1200 - n_fault,
                     "seconds": round(time.time() - t0)},
            "faults": list(FAULTS), "fault_ko": FAULT_KO, "methods": [{k: v for k, v in m.items() if not k.startswith("_")} for m in methods],
            "interlock": interlock_rows, "compensation": comp_rows, "diagnosis": diag_rows, "features": feat_rows,
            "arl": arl_rows, "ewma_exact": ew_exact, "images": images}
    (ROOT / "docs" / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "docs" / "results.md").write_text(to_md(data), encoding="utf-8")
    print(to_md(data))
    print(f"{time.time() - t0:.0f}초")


def charts(img, methods, timeline, pm_far, arl_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for f in ("Noto Sans CJK KR", "NanumGothic", "AppleGothic", "Malgun Gothic"):
        if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
    out = []

    # 1) 방법 × 이상 유형 재현율 히트맵
    M = np.array([[m["_raw"][f] for f in FAULTS] for m in methods])
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(FAULTS)), [FAULT_KO[f] for f in FAULTS])
    ax.set_yticks(range(len(methods)), [f"{m['method']}  (오경보 {m['_far'] * 100:.1f}%)" for m in methods])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.6 else "#212529")
    ax.set_title("이상 유형별 웨이퍼 재현율 (%)  · 아킹은 증상 웨이퍼 35%가 상한", fontsize=10.5)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(img / "recall_heatmap.png")
    plt.close(fig)
    out.append({"file": "recall_heatmap.png", "title": "방법별 · 이상 유형별 재현율"})

    # 2) 챔버 하나의 T²/SPE 추이
    cd, mdl, sc = timeline
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    x = np.arange(len(cd.fault))
    for ax, key, name in ((axes[0], "t2", "Hotelling T²"), (axes[1], "spe", "SPE (Q)")):
        ax.semilogy(x, sc[key], lw=0.7, color="#1c7ed6")
        ax.axhline(mdl.lim[0.99][key], color="#f08c00", ls="--", lw=1, label="99%")
        ax.axhline(mdl.lim[0.999][key], color="#e03131", ls="--", lw=1, label="99.9%")
        ax.axvspan(0, 600, color="#e7f5ff", alpha=.6)
        for f in FAULTS:
            idx = np.flatnonzero(cd.fault == f)
            if len(idx):
                ax.axvspan(idx[0], idx[-1], color="#ffd8a8", alpha=.7)
                if key == "t2":
                    ax.text((idx[0] + idx[-1]) / 2, ax.get_ylim()[1] * 0.55, FAULT_KO[f], ha="center", fontsize=8)
        for pm in range(0, len(x), PM_EVERY):
            ax.axvline(pm, color="#adb5bd", lw=0.6, ls=":")
        ax.set_ylabel(name)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    axes[0].set_title(f"{cd.name}: 파랑 음영 = 학습 구간(600장), 주황 음영 = 이상 구간, 점선 = PM", fontsize=10.5)
    axes[1].set_xlabel("웨이퍼 순번")
    fig.tight_layout()
    fig.savefig(img / "timeline.png")
    plt.close(fig)
    out.append({"file": "timeline.png", "title": "T²·SPE 추이 (챔버 1개, 1,800장)"})

    # 3) PM 주기 위치별 오경보율
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    labels = [f"{k * 50}~{k * 50 + 49}" for k in range(6)]
    for key, color in (("정적(150장 학습)", "#868e96"), ("보정(150장 학습)", "#0b7285")):
        r = pm_far[key][:, 0] / np.maximum(pm_far[key][:, 1], 1) * 100
        ax.plot(labels, r, "o-", color=color, label=key)
    ax.set_xlabel("PM 후 웨이퍼 수")
    ax.set_ylabel("정상 웨이퍼 오경보율 %")
    ax.set_title("PM 직후 150장만으로 학습했을 때", fontsize=10.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(img / "seasoning.png")
    plt.close(fig)
    out.append({"file": "seasoning.png", "title": "시즈닝 보정: PM 주기 후반 오경보"})

    # 4) ARL 검증
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    shifts = [0.5, 1.0, 1.5, 2.0]
    for row, color in zip(arl_rows, ("#868e96", "#0b7285", "#e8590c")):
        ax.semilogy(shifts, [row[str(d)][0] for d in shifts], "o-", color=color, label=f"{row['chart']} 모의")
        ax.semilogy(shifts, [row[str(d)][1] for d in shifts], "x--", color=color, alpha=.6, label=f"{row['chart']} 교과서")
    ax.set_xlabel("평균 이동 (σ)")
    ax.set_ylabel("ARL (첫 신호까지 점 수)")
    ax.set_title("관리도 구현 검증: 작은 이동은 EWMA·CUSUM이 빠름", fontsize=10.5)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(img / "arl.png")
    plt.close(fig)
    out.append({"file": "arl.png", "title": "ARL: 모의실험 vs 교과서"})
    return out


def to_md(d):
    F = d["faults"]
    L = [f"# 탐지 성능 평가 (자동 생성)\n",
         f"시드 {d['meta']['seeds']}개 × 챔버 4개. 이상 웨이퍼 {d['meta']['fault_wafers']:,}장, 정상 평가 웨이퍼 {d['meta']['normal_wafers']:,}장. {d['meta']['seconds']}초.\n",
         "## 1. 방법별 오경보율과 웨이퍼 재현율\n",
         "| 방법 | 오경보율 | " + " | ".join(d["fault_ko"][f] for f in F) + " |", "|---|---|" + "---|" * len(F)]
    for m in d["methods"]:
        L.append(f"| {m['method']} | {m['far']} | " + " | ".join(m["recall"][f] for f in F) + " |")
    L += ["", "## 2. 인터락 규칙 (99.9% 1장 또는 최근 3장 중 2장 경고)\n",
          "| 방법 | 정상 1,000장당 오인터락 | 이상 구간 포착 | " + " | ".join(f"{d['fault_ko'][f]} 지연" for f in F) + " |",
          "|---|---|---|" + "---|" * len(F)]
    for r in d["interlock"]:
        L.append(f"| {r['method']} | {r['false_per_1000']} | {r['caught']} | " +
                 " | ".join("-" if r["delay"][f] is None else f"{r['delay'][f]:g}장" for f in F) + " |")
    L += ["", "## 3. 시즈닝 보정 효과 (PCA)\n", "| 학습 구간 | 보정 | 오경보율 | 전체 재현율 | RF 정합 열화 재현율 |", "|---|---|---|---|---|"]
    for r in d["compensation"]:
        L.append(f"| {r['train']}장 | {'적용' if r['compensate'] else '없음'} | {r['far']} | {r['recall']} | {r['rf']} |")
    L += ["", "## 4. 원인 진단 (PCA+보정, 알람 난 이상 웨이퍼)\n", "| 이상 | 웨이퍼 | 기여도 1위 = 정답 | 2위 안 = 정답 |", "|---|---|---|---|"]
    for f, v in d["diagnosis"].items():
        L.append(f"| {d['fault_ko'][f]} | {v['n']} | {v['top1'] * 100:.0f}% | {v['top2'] * 100:.0f}% |")
    L += ["", "## 5. 특징 설계 비교 (PCA)\n", "| 특징 | 오경보율 | 진공 누설 재현율 | 평균 재현율 |", "|---|---|---|---|"]
    for r in d["features"]:
        L.append(f"| {r['features']} | {r['far']} | {r['leak']} | {r['recall']} |")
    L += ["", "## 6. 관리도 ARL 검증 (모의 / 교과서)\n", "| 관리도 | 0σ | 0.5σ | 1σ | 1.5σ | 2σ |", "|---|---|---|---|---|---|"]
    for r in d["arl"]:
        L.append(f"| {r['chart']} | " + " | ".join(f"{r[k][0]:g} / {r[k][1]:g}" for k in ("0.0", "0.5", "1.0", "1.5", "2.0")) + " |")
    L.append(f"\nEWMA 시간 가변 한계(실제 사용): 0.5σ {d['ewma_exact']['0.5']}, 1σ {d['ewma_exact']['1.0']}, 2σ {d['ewma_exact']['2.0']} "
             "(시작부터 이동이 있으면 점근 한계보다 빨리 잡음)")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
