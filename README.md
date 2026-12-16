# tr-eval-notebooks

[TR-Eval](https://tr-eval.org) koşularını Google Colab'da [`colab` CLI](https://github.com/googlecolab/google-colab-cli) ile çalıştıran betikler. Puanlama ve görevler [tr-eval-harness](https://github.com/tr-eval/tr-eval-harness) deposundadır.

> 🇬🇧 Scripts that run [TR-Eval](https://tr-eval.org) on a Google Colab GPU through the `colab` CLI. The steps below are the same in both languages: create a VM, send a Hugging Face token (gated models only), launch, wait, score, copy the results, stop the VM.

| Dosya / File | Ne yapar / What it does |
|---|---|
| `jobs/launch.py` | Harness'i kurar, model sürümünü sabitler, koşuyu arka planda başlatır / installs the harness, pins the model revision, starts the run in the background |
| `jobs/wait.py` | Koşu bitene kadar ilerlemeyi yazar / prints progress until the run ends |
| `jobs/score.py` | Puanlar ve özeti yazar / scores the run and prints the summary |

## Koşu / Run

Colab GPU'su işlem birimi harcar. / A Colab GPU uses compute units. `colab ssh` varsayılan anahtarını bulamazsa `-i ~/.ssh/ANAHTAR` ekle / add `-i ~/.ssh/KEY` if `colab ssh` does not find your key.

```bash
# 1. VM
colab new -s tr-eval --gpu G4   # v0.1 tablosu G4'te koşuldu / the v0.1 table was run on a G4
colab ssh -s tr-eval -- nvidia-smi --query-gpu=name,memory.total --format=csv

# 2. HF token: yalnız gated modeller için (Llama, Gemma 3); açık modelde bu adımı atla.
#    Only for gated models (Llama, Gemma 3); skip this step for an open model. $HF_TOKEN is set in your shell.
printf %s "$HF_TOKEN" | colab ssh -s tr-eval -- 'umask 077; cat > /root/.hf_token'

# 3. Başlat, bekle, puanla / launch, wait, score
colab exec -s tr-eval --timeout 0 --env MODEL_ID=Qwen/Qwen3-8B --env TRACK=instruct --env REF=v0.1.3 -f jobs/launch.py
colab exec -s tr-eval --timeout 0 -f jobs/wait.py
colab exec -s tr-eval --timeout 0 -f jobs/score.py

# 4. Sonuçları kopyala, VM'i kapat / copy the results, stop the VM
mkdir -p results && colab ssh -s tr-eval -- 'cd /content/tr-eval-harness && tar czf - out' | tar xzf - -C results
colab stop -s tr-eval
```

- `TRACK`: `base` veya / or `instruct`. `REVISION=<sha>`: modeli sabitler / pins the model. `LIMIT=10`: kısa deneme, skor değildir / a short test, not a score.
- v0.1 tablosundaki model sürümleri / model revisions of the v0.1 table: [tr-eval-harness README](https://github.com/tr-eval/tr-eval-harness#sonuçları-yeniden-üretme).
- Skor yalnızca `complete` ve `valid` `true` ise geçerlidir. / A score counts only when `complete` and `valid` are `true`.
- `score.py` modelin yazdığı kodu VM'de çalıştırır; Colab dışında kullanma. / `score.py` runs model-written code on the VM; do not use it outside Colab.

## Lisans / License

Kod / code: [Apache-2.0](LICENSE). Veri setleri ve modeller kendi lisanslarına tabidir, bkz. / datasets and models have their own licenses, see [tr-eval-harness](https://github.com/tr-eval/tr-eval-harness#veri-seti-lisansları-ve-atıf--dataset-licenses-and-credits).

contact@tr-eval.org
