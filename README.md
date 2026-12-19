# Küçük RAG örneği / Small RAG example

Chroma (vektör veritabanı) + çok dilli embedding + Claude ile soru-cevap. Belgeler bir klasörden okunur.
Question answering with Chroma (vector database) + multilingual embeddings + Claude. Documents are read from a folder.

## Kurulum / Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="anahtarın / your key"
```

## Belgelerini ekle / Add your documents

`belgeler/` klasörüne `.txt` veya `.pdf` dosyalarını koy (alt klasörler de okunur). Klasörde üç örnek dosya hazır gelir; silebilir ya da kendi dosyalarınla değiştirebilirsin.
Put `.txt` or `.pdf` files in the `belgeler/` folder (subfolders are read too). Three sample files come with it; you can delete them or replace them with your own.

Başka bir klasör kullanmak için / To use another folder:

```bash
python rag_ornek.py "Sorun / Your question" --klasor belgelerim
```

Not: Taranmış (görüntü) PDF'lerden metin çıkmaz; yalnızca metin içeren PDF'ler okunur.
Note: Scanned (image-only) PDFs produce no text; only PDFs that contain text are read.

## Çalıştırma / Running

```bash
python rag_ornek.py "Yıllık izin kaç gün?"
python rag_ornek.py "How many days can I work remotely per week?"
python rag_ornek.py "Şirketin emeklilik planı nedir?"   # belgelerde yok / not in the documents
```

İlk çalıştırmada embedding modeli internetten indirilir (birkaç yüz MB olabilir).
On the first run the embedding model is downloaded from the internet (it can be a few hundred MB).

Her çalıştırmada belgeler yeniden indekslenir, yani klasöre eklediğin veya sildiğin dosyalar otomatik yansır.
The documents are re-indexed on every run, so files you add or delete in the folder are picked up automatically.

Yanıt önce Türkçe, sonra İngilizce gelir. / The answer comes first in Turkish, then in English.

## Akış / Flow

1. `belgeleri_oku` (read): Klasördeki `.txt` ve `.pdf` dosyaları okunur. / `.txt` and `.pdf` files in the folder are read.
2. `parcala` (chunk): Belgeler örtüşmeli parçalara bölünür. / Documents are split into overlapping chunks.
3. `indeksle` (index): Parçalar embedding'e çevrilip `./chroma_db` klasörüne yazılır. / Chunks are embedded and stored in `./chroma_db`.
4. `ara` (search): Soru aynı modelle vektöre çevrilir, en yakın 3 parça bulunur. / The question is embedded with the same model and the 3 closest chunks are found.
5. `cevapla` (answer): Parçalar prompt'a konur, Claude yalnızca bunlara dayanarak yanıt verir. / The chunks go into the prompt and Claude answers based only on them.

## Daha fazlası / Going further

- Çok sayıda büyük belgen varsa her çalıştırmada yeniden indekslemek yavaşlar; indeksleme adımını ayrı bir komuta almayı düşün. / With many large documents, re-indexing on every run gets slow; consider moving indexing into a separate command.
- Yetki kontrolü gerekiyorsa `metadatas` içine rol/ekip bilgisi ekleyip `query(..., where={...})` ile filtrele. / If you need access control, store role/team info in `metadatas` and filter with `query(..., where={...})`.
- Üretimde pgvector, Qdrant gibi sunucu tabanlı bir veritabanına geçmek isteyebilirsin. / In production you may want a server-based database such as pgvector or Qdrant.
