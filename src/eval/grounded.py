# 사진 기반 정답 비율 분석: 사진을 줬을 때와 (질문만 / 검게 가림) 조건에서 문제별로 맞음/틀림을 비교
import os, numpy as np, pandas as pd
D = os.environ.get('DIR', f"/data/{os.environ.get('USER','user')}")
exec(compile(open(f'{D}/eval_final.py', encoding='utf-8').read().split('# ---------------- LLM 채점')[0], 'eval_top', 'exec'))
# ↑ eval_final.py 앞부분(데이터 읽기, 채점 함수 ok_cur, 모델 딕셔너리 M)만 재사용 (GPU 모델 안 씀)

BLIND = [('질문만', 'answer_absent'), ('가림', 'answer_fullmask')]
def split4(df, blind_col):
    if blind_col not in df: return None
    o, z = ok_cur(df, 'answer_original'), ok_cur(df, blind_col)
    m = o.notna() & z.notna(); o, z = (o[m] == 1), (z[m] == 1); n = len(o)
    if n == 0: return None
    A, B, C, X = (o & z).sum(), (o & ~z).sum(), (~o & z).sum(), (~o & ~z).sum()
    return {'n': n, '둘다 맞음(질문만으로도)': 100 * A / n, '사진 덕분에 맞음': 100 * B / n, '사진 없이만 맞음': 100 * C / n, '둘다 틀림': 100 * X / n,
            '정답 중 사진 기반 비율': 100 * B / (A + B) if A + B else np.nan}
GROUPS = {'일반 2에폭(3회 평균)': ['일반s0', '일반s1', '일반s2'], '일반 5에폭(3회 평균)': ['[e5]일반s10', '[e5]일반s11', '[e5]일반s12']}
def run():
    rows = []
    for typ, sel in (('예/아니오', isyn), ('주관식', lambda d: ~isyn(d))):
        for bl, col in BLIND:
            per = {}
            for name, df in M.items():
                r = split4(df[sel(df)], col)
                if r: per[name] = r
            for gname, members in GROUPS.items():
                got = [per[m] for m in members if m in per]
                if got: per[gname] = {k: float(np.mean([g[k] for g in got])) for k in got[0]}
            skip = [m for m in M if m not in per and m not in GROUPS]
            order = ['전'] + list(GROUPS) + [m for m in per if m not in GROUPS and m != '전' and not m.startswith('일반s') and not m.startswith('[e5]일반')]
            for name in order:
                if name in per: rows.append({'유형': typ, '비교 조건': bl, '모델': name, **per[name]})
            if skip: print(f'※ {typ}/{bl}: 열이 없어 건너뜀 -> {skip}')
    out = pd.DataFrame(rows)
    num = [c for c in out.columns if c not in ('유형', '비교 조건', '모델', 'n')]
    out[num] = out[num].round(1); out['n'] = out['n'].round(0).astype(int)
    out.to_csv('grounded_breakdown.csv', index=False, encoding='utf-8-sig')
    for (typ, bl), g in out.groupby(['유형', '비교 조건'], sort=False):
        print(f"\n[{typ} | 사진 있을 때 vs {bl}] (평가 문제 중 %, 정답 판정은 현재 규칙)"); print(g.drop(columns=['유형', '비교 조건']).to_string(index=False))
if __name__ == '__main__': run()
