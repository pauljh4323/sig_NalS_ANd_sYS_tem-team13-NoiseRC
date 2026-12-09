"""P2 (level-fixed) vs z11a (level-fixed) per-file PESQ on v4 600, grouped by SNR / noise source / input RMS quartile."""
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
from pesq import pesq

R = sys.argv[1]
D = f"{R}/31_err_tta"


def peak(y, p=0.9):
    return y * (p / (np.abs(y).max() + 1e-12))


def score(a):
    clean, y = a
    try:
        return pesq(16000, clean, np.clip(np.round(peak(y) * 32768.0), -32768, 32767), "wb")
    except Exception:  # noqa: BLE001
        return float("nan")


def load_shards(prefix, n_sh, fmt_idx, fmt_out):
    parts = []
    for s in range(n_sh):
        parts.append((np.load(fmt_idx.format(s=s)), np.load(fmt_out.format(s=s))))
    return parts


def main():
    arr = np.load(f"{R}/12_ood_v4/ood_int16.npy")
    meta = pd.read_csv(f"{R}/12_ood_v4/ood_samples.csv")
    fl = pd.read_csv(f"{R}/22_clean_subsets/clean_for_team_z10.csv")
    fl = fl[fl.set == "v4"].reset_index(drop=True)
    P2 = np.zeros((600, 48000))
    cl = fl.idx[fl.clean_for_team].values
    for s in range(4):  # clean 482 cached earlier (29_p2_v4, index j into the clean list)
        P2[cl[np.load(f"{R}/29_p2_v4/p2_idx{s}.npy")]] = np.load(f"{R}/29_p2_v4/p2_out{s}.npy")
    for s in range(6):  # the 118 overlap clips
        P2[np.load(f"{D}/p2_rest_s0_idx{s}.npy")] = np.load(f"{D}/p2_rest_s0_out{s}.npy")
    Z = np.load(f"{D}/z11a_all600.npy").astype(np.float64)
    clean = arr[:, 1].astype(np.float64)
    with Pool(8) as pool:
        p2 = np.array(pool.map(score, [(clean[i], P2[i]) for i in range(600)], chunksize=8))
        z = np.array(pool.map(score, [(clean[i], Z[i]) for i in range(600)], chunksize=8))
    in_rms = np.sqrt((arr[:, 0].astype(np.float64) ** 2).mean(1))
    df = meta.assign(v4_idx=np.arange(600), clean_for_team=fl.sort_values("idx").clean_for_team.values, in_rms=in_rms, p2=p2, z11a=z)
    df["diff"] = df.p2 - df.z11a
    df["rms_q"] = pd.qcut(df.in_rms, 4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"])
    df.to_csv(f"{D}/err_perclip.csv", index=False)
    print("NaN", int(df[["p2", "z11a"]].isna().sum().sum()), flush=True)
    df = df.dropna(subset=["p2", "z11a"])
    rng = np.random.default_rng(0)

    def ci(d):
        d = np.asarray(d)
        if len(d) < 2:
            return "n/a"
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"

    def table(col, title, min_n=1):
        rows = []
        for k, g in df.groupby(col, observed=True):
            if len(g) < min_n:
                continue
            c = g[g.clean_for_team]
            rows.append((k, len(g), len(c), g.p2.mean(), g.z11a.mean(), ci(g["diff"]), ci(c["diff"]) if len(c) > 1 else "n/a"))
        print(f"\n### {title}\n\n| 구간 | 파일 수(600) | 그중 겹침 없음 | P2 | z11a | P2−z11a (600) [95% CI] | P2−z11a (겹침 없음만) [95% CI] |\n|---|---|---|---|---|---|---|")
        for k, n, nc, a, b, c1, c2 in rows:
            print(f"| {k} | {n} | {nc} | {a:.3f} | {b:.3f} | {c1} | {c2} |")
        return rows

    all_rows = []
    for col, title, mn in (("snr_db", "입력 SNR(dB)", 1), ("split", "잡음 출처(split)", 1), ("rms_q", "입력 RMS 사분위", 1)):
        for r in table(col, title, mn):
            all_rows.append((col, *r))
    nz = df.groupby("noise").size()
    print("\n(noise 열 고유값 수:", int(nz.shape[0]), ", 파일 수 최대", int(nz.max()), ", 10개 이상인 값", int((nz >= 10).sum()), ")")
    table("noise", "잡음 종류(noise 열, 파일 10개 이상)", 10)
    print("\n### 전체")
    print(f"600: P2 {df.p2.mean():.4f} z11a {df.z11a.mean():.4f} 차이 {ci(df['diff'])}")
    c = df[df.clean_for_team]; o = df[~df.clean_for_team]
    print(f"겹침 없음 {len(c)}: P2 {c.p2.mean():.4f} z11a {c.z11a.mean():.4f} 차이 {ci(c['diff'])}")
    print(f"팀 풀과 겹침 {len(o)}: P2 {o.p2.mean():.4f} z11a {o.z11a.mean():.4f} 차이 {ci(o['diff'])}")
    low = sorted([r for r in all_rows if r[2] >= 20], key=lambda r: r[4])[:3]
    print("\n### P2가 가장 낮은 구간 3개 (파일 수 20 이상, 겹침 없음 포함 600 기준)")
    for col, k, n, nc, a, b, c1, c2 in low:
        print(f"- {col}={k}: P2 {a:.3f} (z11a {b:.3f}, 차이 {c1}, n={n})")
    print("\n### P2 − z11a가 음수인 구간 (95% CI 상한이 0 미만이면 확실한 음수, 600 기준)")
    neg = [r for r in all_rows if not r[6].startswith("n/a") and float(r[6].split("[")[1].split(",")[1].rstrip("]")) < 0]
    print("\n".join(f"- {r[0]}={r[1]}: {r[6]}" for r in neg) if neg else "- 없음 (모든 구간에서 차이의 신뢰구간 상한이 0 이상이 아닌 구간이 없다는 뜻이 아니라, 음수로 확정된 구간이 없음)")
    print("\n### 점수가 가장 낮은 파일 10개 (P2 기준)\n\n| v4 idx | SNR | 잡음 출처 | noise | 입력 RMS | P2 | z11a | 겹침 없음 |\n|---|---|---|---|---|---|---|---|")
    for _, r in df.nsmallest(10, "p2").iterrows():
        print(f"| {int(r.v4_idx)} | {int(r.snr_db)} | {r.split} | {r.noise} | {r.in_rms:.1f} | {r.p2:.3f} | {r.z11a:.3f} | {bool(r.clean_for_team)} |")


main()
