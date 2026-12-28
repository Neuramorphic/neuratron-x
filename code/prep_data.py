"""Download FineWeb-Edu sample-10BT shards and tokenize with GPT-2 BPE into uint16 memmaps."""
import os, sys, numpy as np, multiprocessing as mp
import pyarrow.parquet as pq, tiktoken

OUT = sys.argv[1] if len(sys.argv) > 1 else "/data"
SHARDS = [f"{i:03d}_00000.parquet" for i in range(int(os.environ.get("NSHARD", "2")))]
BASE = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/"
enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token


def tok(text):
    return np.array(enc.encode_ordinary(text) + [EOT], dtype=np.uint16)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    arrs = []
    for s in SHARDS:
        path = os.path.join(OUT, s)
        if not os.path.exists(path):
            os.system(f"curl -sL -o {path} {BASE}{s}")
        texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
        with mp.Pool(os.cpu_count()) as pool:
            arrs.extend(pool.imap(tok, texts, chunksize=256))
        print(s, len(texts), "docs", flush=True)
    allt = np.concatenate(arrs)
    nval = 2_000_000
    allt[:nval].tofile(os.path.join(OUT, "val.bin"))
    allt[nval:].tofile(os.path.join(OUT, "train.bin"))
    print("tokens", len(allt), flush=True)
