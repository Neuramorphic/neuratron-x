"""FineWeb-Edu sample/100BT -> GPT-2 BPE uint16 memmaps, streamed (nothing is held whole in memory).
Same tokenization as prep_data.py (encode_ordinary + EOT after every document).
  train.bin: files 000_00000 .. 002_00009 (30 files, ~22B tokens), in file and row order
  val.bin:   first 2M tokens of 013_00000, a file no training token comes from
Writes manifest.json (docs and tokens per file, SHA-256 of both outputs)."""
import os, sys, json, hashlib, threading, subprocess, numpy as np, multiprocessing as mp
import pyarrow.parquet as pq, tiktoken

OUT = sys.argv[1] if len(sys.argv) > 1 else "/data"
BASE = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/100BT/"
TRAIN = [f"{i:03d}_{j:05d}.parquet" for i in range(3) for j in range(10)]
VAL = "013_00000.parquet"
NVAL = 2_000_000
enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token


def tok(text):
    return np.array(enc.encode_ordinary(text) + [EOT], dtype=np.uint16)


def fetch(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        subprocess.run(["curl", "-sfL", "--retry", "5", "-o", path + ".part", BASE + name], check=True)
        os.replace(path + ".part", path)
    return path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    man = {"source": BASE, "train_files": [], "val_file": VAL}
    pool = mp.Pool(os.cpu_count())
    # validation first (small): first NVAL tokens of VAL
    vp = fetch(VAL); got = []; n = 0
    for b in pq.ParquetFile(vp).iter_batches(columns=["text"], batch_size=4096):
        for t in pool.imap(tok, b.column(0).to_pylist(), chunksize=64):
            got.append(t); n += len(t)
        if n >= NVAL:
            break
    v = np.concatenate(got)[:NVAL]; v.tofile(os.path.join(OUT, "val.bin")); os.remove(vp)
    man["val_tokens"] = int(len(v))
    # training files, next one downloading while the current one is tokenized
    nxt = {}
    def pre(i):
        if i < len(TRAIN):
            th = threading.Thread(target=lambda: nxt.__setitem__(i, fetch(TRAIN[i]))); th.start(); return th
    th = pre(0); total = 0
    with open(os.path.join(OUT, "train.bin"), "wb") as fo:
        for i, name in enumerate(TRAIN):
            th.join(); path = nxt.pop(i); th = pre(i + 1)
            docs = ntok = 0
            for b in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=8192):
                arrs = pool.map(tok, b.column(0).to_pylist(), chunksize=128)
                a = np.concatenate(arrs); a.tofile(fo)
                docs += len(arrs); ntok += len(a)
            os.remove(path); total += ntok
            man["train_files"].append({"file": name, "docs": docs, "tokens": ntok})
            print(name, docs, "docs", ntok, "tokens", "total", total, flush=True)
    man["train_tokens"] = total
    man["sha256"] = {f: sha(os.path.join(OUT, f)) for f in ("train.bin", "val.bin")}
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print("tokens", total, flush=True)
