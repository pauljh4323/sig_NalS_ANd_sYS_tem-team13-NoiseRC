"""Apply the K=4 (TF-Locoformer) change to a copy of the team repository (tag sub-20261209 / main 22f96db).

usage: python apply.py <team repo> <post-filter .pt> <tfloco_dns.pth>
Copies the vendored model, p2_fusion.py and configs/submission_k4.yaml, the two weight files, edits main.py
(model loading, timing, default config) and requirements.txt. configs/submission.yaml and post_p2.pt are kept,
so `python main.py --config configs/submission.yaml` still runs P2.
"""
import shutil
import sys
from pathlib import Path

here, repo, post, tf = Path(__file__).resolve().parent, Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
for sub in ("src", "configs"):
    shutil.copytree(here / sub, repo / sub, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
shutil.copyfile(post, repo / "weights" / "post_k4.pt")
shutil.copyfile(tf, repo / "weights" / "tfloco_dns.pth")


def edit(name, pairs):
    path = repo / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        assert text.count(old) == 1, (name, old, text.count(old))
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8", newline="\n")


edit("main.py", [
    ('"configs" / "submission.yaml"', '"configs" / "submission_k4.yaml"'),
    ('keys = ("weights", "post_weights", "mpsenet_weights", "zip_weights")',
     'keys = ("weights", "post_weights", "mpsenet_weights", "zip_weights", "tfloco_weights")'),
    ('("z11a", "mpsenet", "zip", "post")', '("z11a", "mpsenet", "zip", "tfloco", "post")'),
])
req = repo / "requirements.txt"
req.write_text(req.read_text(encoding="utf-8").rstrip("\n") + "\nrotary-embedding-torch==0.9.2\neinops==0.8.2\npackaging==26.4\n",
               encoding="utf-8", newline="\n")
print("applied to", repo)
