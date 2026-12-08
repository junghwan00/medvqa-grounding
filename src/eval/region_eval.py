# 영역 실험 결과 요약: [A] 영역 가림 정확도  [B] 중요도 지도 vs 박스(맞힌/틀린 케이스, 모델 비교)  [C] 예시 그림
import os, json, numpy as np, pandas as pd
from slake_common import ok_series
D = os.environ.get('OUTDIR', f"/data/{os.environ.get('USER','user')}"); rng = np.random.default_rng(0)
NAME = {'llava': 'LLaVA-Med', 'qwen': 'Qwen3.5-4B'}
def boot(x, n=2000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return np.nan, np.nan, np.nan
    mu = rng.choice(x, (n, len(x))).mean(1); return x.mean(), np.percentile(mu, 2.5), np.percentile(mu, 97.5)
fmt = lambda t: f"{100*t[0]:+.1f}%p [{100*t[1]:+.1f}, {100*t[2]:+.1f}]"
RES = {}
for tag in NAME:
    f = f"{D}/slake_{tag}_results.csv"
    if os.path.exists(f): RES[tag] = pd.read_csv(f, keep_default_na=False).set_index('idx')

print("[A] 영역 기반 가림: 정답 영역을 가렸을 때 vs 같은 크기의 엉뚱한 영역을 가렸을 때 (정확도 %)")
for tag in NAME:
    f = f"{D}/slake_region_{tag}_mask.csv"
    if tag not in RES or not os.path.exists(f): continue
    mk = pd.read_csv(f, keep_default_na=False).set_index('idx'); sub = RES[tag].join(mk, how='inner').reset_index()
    sub['rand_avg'] = (ok_series(sub, 'answer_hide_r1') + ok_series(sub, 'answer_hide_r2')) / 2
    sub['o'], sub['g'], sub['fm'], sub['on'] = ok_series(sub, 'answer_original'), ok_series(sub, 'answer_hide_gt'), ok_series(sub, 'answer_fullmask'), ok_series(sub, 'answer_only_gt')
    yn = sub['gt_answer'].astype(str).str.lower().isin(['yes', 'no'])
    print(f"\n  {NAME[tag]} (영역 연결된 문항 {len(sub)}개)")
    rows = []
    for typ, s in (('예/아니오', sub[yn]), ('주관식', sub[~yn]), ('전체', sub)):
        if len(s) == 0: continue
        d = s['rand_avg'] - s['g']; mu = boot(d)
        c = s[s['o'] == 1]
        rows.append({'유형': typ, 'n': len(s), '원본': round(100 * s['o'].mean(), 1), '정답영역 가림': round(100 * s['g'].mean(), 1), '엉뚱한영역 가림': round(100 * s['rand_avg'].mean(), 1),
                     '정답영역만 남김': round(100 * s['on'].mean(), 1), '전체 가림': round(100 * s['fm'].mean(), 1), '효과(엉뚱-정답) 95%CI': fmt(mu),
                     '원본 맞힌 문항 중 정답영역 가리면 틀림%': round(100 * (c['g'] == 0).mean(), 1) if len(c) else np.nan, '엉뚱한영역 가리면 틀림%': round(100 * (1 - c['rand_avg']).mean(), 1) if len(c) else np.nan})
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30); print(pd.DataFrame(rows).to_string(index=False))
print("\n  (효과 = 엉뚱한 영역을 가렸을 때 정확도 - 정답 영역을 가렸을 때 정확도. 양수이고 신뢰구간이 0을 넘지 않으면 정답 영역을 보고 답한다는 증거)")

print("\n[B] 중요도 지도(가려 보기) vs 정답 박스. 무작위라면 AUC 0.5, 포인팅 = 박스 넓이 비율, lift 1")
AT = {}
for tag in NAME:
    f = f"{D}/slake_region_{tag}_attr.csv"
    if tag not in RES or not os.path.exists(f): continue
    a = pd.read_csv(f, keep_default_na=False).set_index('idx'); a = a.join(RES[tag][['question', 'gt_answer', 'answer_original']], how='inner').reset_index()
    a['correct'] = ok_series(a, 'answer_original') == 1; a['yn'] = a['gt_answer'].astype(str).str.lower().isin(['yes', 'no']); AT[tag] = a
    print(f"\n  {NAME[tag]}: 문항 {len(a)}개 (맞힘 {int(a.correct.sum())}, 틀림 {int((~a.correct).sum())}) | 박스 평균 넓이 {a.area.mean():.3f}")
    rows = []
    for lab, s in (('전체', a), ('맞힌 케이스', a[a.correct]), ('틀린 케이스', a[~a.correct]), ('예/아니오', a[a.yn]), ('주관식', a[~a.yn])):
        if len(s): rows.append({'구분': lab, 'n': len(s), '포인팅(박스 안)': round(s.pointing.mean(), 3), '박스 안 중요도 비율': round(s.in_box.mean(), 3), 'lift': round(s.lift.mean(), 2), 'AUC': round(s.auc.mean(), 3)})
    print(pd.DataFrame(rows).to_string(index=False))
    for met in ('auc', 'lift', 'pointing'):
        x, y = a[a.correct][met].values, a[~a.correct][met].values
        if len(x) > 1 and len(y) > 1:
            dd = rng.choice(x[~np.isnan(x)], (2000, len(x))).mean(1) - rng.choice(y[~np.isnan(y)], (2000, len(y))).mean(1)
            print(f"     맞힌 - 틀린 ({met}): {np.nanmean(x)-np.nanmean(y):+.3f}  95%CI [{np.percentile(dd,2.5):+.3f}, {np.percentile(dd,97.5):+.3f}]")
if len(AT) == 2:
    j = AT['llava'].merge(AT['qwen'], on='idx', suffixes=('_L', '_Q'))
    print(f"\n  [모델 비교] 같은 문항 {len(j)}개에서 Qwen - LLaVA-Med")
    for met in ('auc', 'lift', 'pointing'):
        d = (j[met + '_Q'] - j[met + '_L']).values; mu, lo, hi = boot(d); print(f"     {met}: {mu:+.3f}  95%CI [{lo:+.3f}, {hi:+.3f}]")
    print(f"     정답률: LLaVA-Med {100*j.correct_L.mean():.1f}% / Qwen {100*j.correct_Q.mean():.1f}%")
    both = j[j.correct_L & j.correct_Q]; qo = j[~j.correct_L & j.correct_Q]
    print(f"     둘 다 맞힘 {len(both)}개, Qwen만 맞힘 {len(qo)}개, LLaVA만 맞힘 {len(j[j.correct_L & ~j.correct_Q])}개, 둘 다 틀림 {len(j[~j.correct_L & ~j.correct_Q])}개")
    if len(qo) > 1: print(f"     'Qwen만 맞힌' 문항에서 AUC: Qwen {qo.auc_Q.mean():.3f} / LLaVA-Med {qo.auc_L.mean():.3f}")
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from PIL import Image
        hl, hq = dict(np.load(f"{D}/slake_region_llava_attr_heat.npz")), dict(np.load(f"{D}/slake_region_qwen_attr_heat.npz"))
        Q = pd.read_csv(f"{D}/slake_region_q.csv", keep_default_na=False).set_index('idx')
        j['dq'] = j.auc_Q - j.auc_L; pick = pd.concat([j.sort_values('dq', ascending=False).head(3), j.sort_values('dq').head(2)])
        fig, ax = plt.subplots(len(pick), 3, figsize=(8, 2.6 * len(pick)))
        for r_i, (_, row) in enumerate(pick.iterrows()):
            idx = int(row.idx); qq = Q.loc[idx]; img = Image.open(qq.img_path).convert('RGB'); W, H = img.size; boxes = json.loads(qq.boxes_json)
            for c_i, (title, hm) in enumerate((('image + box', None), (f"LLaVA-Med ({'O' if row.correct_L else 'X'})", hl[str(idx)]), (f"Qwen ({'O' if row.correct_Q else 'X'})", hq[str(idx)]))):
                a_ = ax[r_i][c_i]; a_.imshow(img); a_.axis('off'); a_.set_title(title if r_i else title, fontsize=8)
                if hm is not None: a_.imshow(np.maximum(hm, 0), extent=(0, W, H, 0), alpha=0.5, cmap='jet')
                for x1, y1, x2, y2 in boxes: a_.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec='white', lw=1.5))
            ax[r_i][0].set_title(qq.question[:45] + ' / ' + str(qq.gt_answer)[:15], fontsize=7)
        plt.tight_layout(); plt.savefig(f"{D}/region_examples.png", dpi=150); print("\n  예시 그림 저장:", f"{D}/region_examples.png")
    except Exception as e: print("  (예시 그림 생략:", type(e).__name__, e, ")")
