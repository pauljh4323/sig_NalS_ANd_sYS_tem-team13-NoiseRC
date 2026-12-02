"""외부 학습 데이터 내려받기 (Colab 로컬 디스크 /content/ext_data). 이어받기(curl -C -) 지원, 실패해도 다음 데이터로 진행.

사용: python fetch_datasets.py --out /content/ext_data [--only musan librispeech ...] [--probe]
  --probe : 내려받지 않고 접속 가능 여부와 크기(MB)만 출력
출처와 라이선스는 colab/external/SOURCES.md 참고. 평가셋 오염 방지: NOISEX babble, DEMAND 평가용 8곳은 받지 않거나 학습에서 제외한다.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

# name: (url, 파일명, 압축 해제 명령(작업 폴더 기준), 비고)
DATASETS = {
    "esc50": ("https://github.com/karoldvl/ESC-50/archive/master.zip", "esc50.zip", ["unzip", "-q", "-o", "esc50.zip"]),
    "musan": ("https://openslr.elda.org/resources/17/musan.tar.gz", "musan.tar.gz",
              ["tar", "xzf", "musan.tar.gz", "--wildcards", "musan/noise/*", "musan/music/*"]),
    "librispeech": ("https://openslr.elda.org/resources/12/train-clean-100.tar.gz", "train-clean-100.tar.gz",
                    ["tar", "xzf", "train-clean-100.tar.gz"]),
    "vctk": ("https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip", "vctk.zip",
             ["unzip", "-q", "-o", "vctk.zip"]),
    # FSD50K 평가 분할(1만 클립, 200종). 라이선스는 클립별(prep_fsd50k.py가 CC0/CC-BY만 사용)
    "fsd50k_meta": ("https://zenodo.org/records/4060432/files/FSD50K.metadata.zip", "fsd50k_meta.zip",
                    ["unzip", "-q", "-o", "fsd50k_meta.zip"]),
    "fsd50k_eval": ("https://zenodo.org/records/4060432/files/FSD50K.eval_audio.zip", "fsd50k_eval.zip",
                    ["unzip", "-q", "-o", "fsd50k_eval.zip"]),
    "wham_noise": ("https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip", "wham_noise.zip",
                   ["unzip", "-q", "-o", "wham_noise.zip"]),
}
NOISEX = ["buccaneer1", "buccaneer2", "destroyerengine", "destroyerops", "f16", "factory1", "factory2", "hfchannel",
          "leopard", "m109", "machinegun", "pink", "volvo", "white"]   # babble 제외(평가용)


def size_mb(url):
    r = subprocess.run(["curl", "-sIL", "--max-time", "30", "-A", "colab-research/1.0", url], capture_output=True, text=True)
    sizes = [int(l.split(":")[1]) for l in r.stdout.splitlines() if l.lower().startswith("content-length:")]
    code = [l for l in r.stdout.splitlines() if l.startswith("HTTP")][-1:] or ["no response"]
    return code[0], (round(sizes[-1] / 1e6) if sizes else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = args.only or list(DATASETS) + ["noisex"]
    for name in names:
        t = time.time()
        d = args.out / name
        d.mkdir(exist_ok=True)
        if name == "noisex":
            urls = [(f"http://spib.linse.ufsc.br/data/noise/{n}.mat", f"{n}.mat") for n in NOISEX]
            if args.probe:
                print("noisex", size_mb(urls[0][0]), flush=True)
                continue
            for u, f in urls:
                subprocess.run(["curl", "-sL", "--fail", "-C", "-", "-o", str(d / f), u])
            print(f"[{name}] {len(list(d.glob('*.mat')))}개 완료 {time.time() - t:.0f}s", flush=True)
            continue
        url, fname, extract = DATASETS[name]
        if args.probe:
            print(name, size_mb(url), flush=True)
            continue
        r = subprocess.run(["curl", "-L", "--fail", "-sS", "-C", "-", "-A", "colab-research/1.0", "-o", str(d / fname), url])
        if r.returncode:
            print(f"[{name}] 다운로드 실패 (curl {r.returncode})", flush=True)
            continue
        r = subprocess.run(extract, cwd=d)
        if r.returncode == 0:
            (d / fname).unlink()                                   # 디스크 절약
        print(f"[{name}] {'완료' if r.returncode == 0 else '압축 해제 실패'} {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
