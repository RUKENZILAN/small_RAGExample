# Küçük RAG örneği / Small RAG example

Chroma (vektör veritabanı) + çok dilli embedding + Claude ile soru-cevap.
Question answering with Chroma (vector database) + multilingual embeddings + Claude.

## Kurulum / Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="anahtarın / your key"
```

## Çalıştırma / Running

```bash
python rag_ornek.py "Yıllık izin kaç gün?"
python rag_ornek.py "How many days can I work remotely per week?"
python rag_ornek.py "Şirketin emeklilik planı nedir?"   # belgelerde yok / not in the documents
```

İlk çalıştırmada embedding modeli internetten indirilir (birkaç yüz MB olabilir).
On the first run the embedding model is downloaded from the internet (it can be a few hundred MB).

Yanıt önce Türkçe, sonra İngilizce gelir.
The answer comes first in Turkish, then in English.

## Akış / Flow

1. `parcala` (chunk): Belgeler örtüşmeli parçalara bölünür. / Documents are split into overlapping chunks.
2. `indeksle` (index): Parçalar embedding'e çevrilip `./chroma_db` klasörüne yazılır. / Chunks are embedded and stored in `./chroma_db`.
3. `ara` (search): Soru aynı modelle vektöre çevrilir, en yakın 3 parça bulunur. / The question is embedded with the same model and the 3 closest chunks are found.
4. `cevapla` (answer): Parçalar prompt'a konur, Claude yalnızca bunlara dayanarak yanıt verir. / The chunks go into the prompt and Claude answers based only on them.

## Kendi verine uyarlamak için / Adapting it to your data

- `BELGELER` listesini kendi dosyalarını okuyan koda çevir. / Replace the `BELGELER` list with code that reads your own files.
- Parça boyutunu ve `k` değerini kendi belgelerinle dene. / Tune the chunk size and `k` with your own documents.
- Yetki kontrolü gerekiyorsa `metadatas` içine rol/ekip bilgisi ekleyip `query(..., where={...})` ile filtrele. / If you need access control, store role/team info in `metadatas` and filter with `query(..., where={...})`.
- Üretimde pgvector, Qdrant gibi sunucu tabanlı bir veritabanına geçmek isteyebilirsin. / In production you may want a server-based database such as pgvector or Qdrant.
