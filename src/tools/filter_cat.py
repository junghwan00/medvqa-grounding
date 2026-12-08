import warnings; warnings.filterwarnings("ignore")
import re, sys
import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path, keep_default_na=False)
for c in ['ok_original', 'ok_fullmask', 'ok_replaced']:
    df[c] = df[c].map({'True': True, 'False': False, True: True, False: False}).astype('object')
    df.loc[~df[c].isin([True, False]), c] = None

q = df['question'].astype(str).str.lower()

ASK_MOD = r"(what (type|kind|modality)|which modality|what is the (imaging )?modality|is this (a|an|the)? ?(ct|mri|mr|x-?ray|xray|ultrasound|scan|radiograph|image|picture))"
ORGAN = r"(which organ|what organ|organ system|which part of the body|what part of the body|body part|which region|what region of the body|anatomical (region|location|area)|is this (a|an|the)? ?(image|picture|scan|film|ct|mri|x-?ray|xray)? ?(of|from) (the )?(chest|head|brain|abdomen|abdominal|lung|liver|kidney|pelvis|spine|heart|neck|thorax))"
cat_mod = q.str.contains(ASK_MOD) | q.str.contains(ORGAN)

PLANE = r"\b(axial|sagittal|coronal|transverse|plane|view|pa |ap |lateral|contrast|t1|t2|flair|weighted|window)\b"
cat_plane = q.str.contains(PLANE) & ~cat_mod

df['grp'] = 'other'
df.loc[cat_plane, 'grp'] = 'plane_seq'
df.loc[cat_mod, 'grp'] = 'modality_organ'

def pct(x): return f"{x:.1%}" if pd.notna(x) else "-"
def stat(g, tag):
    out = []
    for c, n in [('ok_original', '원본'), ('ok_fullmask', '전체가림'), ('ok_replaced', '교체')]:
        v = g[c].dropna().astype(float)
        out.append(f"{n} {pct(v.mean())}(n={len(v)})")
    print(f"{tag} ({len(g)}개): " + " | ".join(out))

def keep(g, tag):
    b = g[g['ok_original'] == True]
    parts = []
    for c, n in [('ok_fullmask', '가려도'), ('ok_replaced', '교체해도')]:
        v = b[c].dropna().astype(float)
        if len(v): parts.append(f"{n} 계속 맞힘 {pct(v.mean())}(n={len(v)})")
    print(f"{tag}: 원본에서 맞힌 {len(b)}개 중 " + " | ".join(parts))

print("질문 분류 개수:\n" + df['grp'].value_counts().to_string())
print("\n===== A. 전체 (지금까지) =====")
stat(df, "전체"); keep(df, "전체")
print("\n===== B. 촬영방식/부위 묻는 질문 =====")
g = df[df.grp == 'modality_organ']; stat(g, "촬영방식·부위 질문"); keep(g, "촬영방식·부위 질문")
print("\n===== C. 촬영방식/부위 질문을 뺀 나머지 (교수님 제안) =====")
g = df[df.grp != 'modality_organ']; stat(g, "제외 후"); keep(g, "제외 후")
print("\n===== D. 면/조영 질문도 같이 뺀 경우 =====")
g = df[df.grp == 'other']; stat(g, "더 엄격하게"); keep(g, "더 엄격하게")

print("\n===== 분류가 맞는지 눈으로 확인 (각 그룹 앞 15개) =====")
for k in ['modality_organ', 'plane_seq']:
    print(f"\n[{k}]")
    for s in df[df.grp == k]['question'].head(15): print("  -", s)
df.to_csv(path.replace('.csv', '_grp.csv'), index=False)
