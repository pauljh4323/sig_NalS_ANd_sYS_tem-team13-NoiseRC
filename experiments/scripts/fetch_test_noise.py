"""평가 전용 잡음 코퍼스 다운로드 (학습에 쓰지 않는다. 우리 학습·팀원 학습 어디에도 없는 소스).

  wham_tt      : WHAM! noise 의 테스트 분할(tt)만 HTTP range 로 추출 (전체 18 GB zip 을 받지 않음). CC BY-NC 4.0
  urbansound8k : UrbanSound8K 6 GB tar.gz 를 스트리밍으로 풀기. CC BY-NC (Freesound 클립)
  fsdnoisy18k  : FSDnoisy18k 의 테스트 오디오 304 MB + 메타. CC BY / CC0 (Freesound 클립)
Freesound 에서 온 두 코퍼스는 학습 풀(ESC-50, FSD50K)과 같은 원본 클립이 겹칠 수 있으므로, 이후 prep 단계에서
Freesound ID 로 중복을 제거한다.
사용: python fetch_test_noise.py --dest /content/ext_test [--only wham_tt urbansound8k fsdnoisy18k]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

UA = "colab-research/1.0"
WHAM = "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip"
URBAN = "https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz"
FSDN = {"FSDnoisy18k.audio_test.zip": "https://zenodo.org/records/2529934/files/FSDnoisy18k.audio_test.zip",
        "FSDnoisy18k.meta.zip": "https://zenodo.org/records/2529934/files/FSDnoisy18k.meta.zip"}


def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)


def summarize(name, root):
    files = [p for p in Path(root).rglob("*") if p.is_file()]
    wavs = [p for p in files if p.suffix.lower() == ".wav"]
    print(f"[{name}] 파일 {len(files)}개 (wav {len(wavs)}개), {sum(p.stat().st_size for p in files) / 1e9:.2f} GB", flush=True)
    return len(wavs)


def fetch_wham_tt(dest):
    from remotezip import RemoteZip
    out = dest / "wham_tt"
    out.mkdir(parents=True, exist_ok=True)
    with RemoteZip(WHAM, headers={"User-Agent": UA}) as z:
        names = [i.filename for i in z.infolist() if i.filename.lower().endswith(".wav")]
        print("WHAM 전체 wav", len(names), "예:", names[:2], flush=True)
        tt = [n for n in names if "/tt/" in n]
        assert tt, "tt 분할을 찾지 못함: 폴더 구조 확인 필요"
        for k, n in enumerate(tt):
            z.extract(n, out)
            if k % 500 == 0:
                print(f"  wham tt {k}/{len(tt)}", flush=True)
    return summarize("wham_tt", out)


def fetch_urban(dest):
    out = dest / "urbansound8k"
    out.mkdir(parents=True, exist_ok=True)
    sh(f"curl -sL -A '{UA}' '{URBAN}' | tar -xz -C '{out}'")
    return summarize("urbansound8k", out)


def fetch_fsdnoisy(dest):
    out = dest / "fsdnoisy18k"
    out.mkdir(parents=True, exist_ok=True)
    for fn, url in FSDN.items():
        sh(f"curl -sL -A '{UA}' -o '{out / fn}' '{url}' && unzip -q -o '{out / fn}' -d '{out}'")
    return summarize("fsdnoisy18k", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, type=Path)
    ap.add_argument("--only", nargs="*", default=["fsdnoisy18k", "wham_tt", "urbansound8k"])
    a = ap.parse_args()
    steps = {"wham_tt": fetch_wham_tt, "urbansound8k": fetch_urban, "fsdnoisy18k": fetch_fsdnoisy}
    for name in a.only:
        t0 = time.time()
        n = steps[name](a.dest)
        print(f"== {name} 완료 wav {n}개, {time.time() - t0:.0f}s", flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
