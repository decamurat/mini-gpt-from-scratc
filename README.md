# MiniGPT

Transformer'ın temel parçalarını daha iyi anlamak için PyTorch ile yazdığım küçük
bir character-level dil modeli. Attention katmanları hazır Transformer sınıfları
kullanılmadan, doğrudan tensor işlemleriyle oluşturuldu.

## Kurulum

Python 3.10+ yeterli.

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Eğitim

Proje ana klasöründe çalıştırın:

```bash
python src/training.py
```

Kod eğitim metnini `data/train.txt` dosyasından okur. İşlem bittiğinde ağırlıklar
`checkpoints/model.pt` içine kaydedilir.

## Metin üretimi

```bash
python src/generate.py
```

Prompt, temperature ve top-p gibi ayarlar `src/generate.py` dosyasının başında.
Bu script yeniden eğitim yapmadan kayıtlı modeli yükler.

## Dosya yapısı

- `src/config.py`: ortak hiperparametreler ve proje yolları
- `src/tokenizer.py`: character-level encode/decode işlemleri
- `src/dataset.py`: veri yükleme, train/test ayrımı ve batch üretimi
- `src/attention.py`: attention ve Transformer blokları
- `src/model.py`: MiniGPT mimarisi ve autoregressive üretim metodu
- `src/training.py`: eğitim, değerlendirme ve checkpoint kaydetme
- `src/generate.py`: checkpoint yükleyerek metin üretme
