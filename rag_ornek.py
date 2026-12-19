"""Küçük bir RAG örneği: Chroma + çok dilli embedding + Claude.
A small RAG example: Chroma + multilingual embeddings + Claude.

Belgeler bir klasörden (.txt ve .pdf) okunur. / Documents are read from a folder (.txt and .pdf).

Kullanım / Usage:
    export ANTHROPIC_API_KEY="..."
    python rag_ornek.py "Yıllık izin kaç gün?"
    python rag_ornek.py "How many days of annual leave do I get?" --klasor belgelerim
"""

import argparse
import sys
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from anthropic import Anthropic

MODEL = "claude-sonnet-5-5"


def belgeleri_oku(klasor: str) -> list[dict]:
    """Klasördeki .txt ve .pdf dosyalarını (alt klasörler dahil) okur.
    Reads .txt and .pdf files in the folder (including subfolders)."""
    belgeler = []
    for yol in sorted(Path(klasor).rglob("*")):
        uzanti = yol.suffix.lower()
        if uzanti == ".txt":
            metin = yol.read_text(encoding="utf-8")
        elif uzanti == ".pdf":
            okuyucu = PdfReader(str(yol))
            metin = "\n".join(sayfa.extract_text() or "" for sayfa in okuyucu.pages)
        else:
            continue  # Desteklenmeyen dosya türleri atlanır. / Unsupported file types are skipped.
        if metin.strip():
            belgeler.append({"kaynak": yol.name, "metin": metin})
    return belgeler


def parcala(metin: str, boyut: int = 700, ortusme: int = 100) -> list[str]:
    """Metni karakter bazında, parçalar arasında örtüşme bırakarak böler.
    Splits text by characters, leaving an overlap between chunks."""
    parcalar = []
    baslangic = 0
    while baslangic < len(metin):
        parcalar.append(metin[baslangic : baslangic + boyut])
        baslangic += boyut - ortusme
    return parcalar


# Türkçe ve İngilizce için çok dilli bir embedding modeli kullanıyoruz.
# We use a multilingual embedding model so Turkish and English both work.
embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)
db = chromadb.PersistentClient(path="./chroma_db")
koleksiyon = db.get_or_create_collection("belgeler", embedding_function=embedding)


def indeksle(belgeler: list[dict]) -> None:
    """Eski kayıtları silip belgeleri yeniden indeksler; böylece silinen dosyalar aramada kalmaz.
    Clears old records and re-indexes the documents, so deleted files don't linger in search."""
    eski = koleksiyon.get()["ids"]
    if eski:
        koleksiyon.delete(ids=eski)

    ids, metinler, metalar = [], [], []
    for belge in belgeler:
        for i, parca in enumerate(parcala(belge["metin"])):
            ids.append(f"{belge['kaynak']}-{i}")
            metinler.append(parca)
            metalar.append({"kaynak": belge["kaynak"]})
    koleksiyon.upsert(ids=ids, documents=metinler, metadatas=metalar)


def ara(soru: str, k: int = 3) -> list[dict]:
    """Soruya en yakın k parçayı döndürür.
    Returns the k chunks closest to the question."""
    sonuc = koleksiyon.query(query_texts=[soru], n_results=k)
    return [
        {"metin": m, "kaynak": meta["kaynak"]}
        for m, meta in zip(sonuc["documents"][0], sonuc["metadatas"][0])
    ]


def cevapla(soru: str) -> str:
    """Bulunan parçalarla prompt kurar ve Claude'dan iki dilli yanıt ister.
    Builds the prompt from the retrieved chunks and asks Claude for a bilingual answer."""
    parcalar = ara(soru)
    baglam = "\n\n".join(
        f"[Kaynak / Source {i}: {p['kaynak']}]\n{p['metin']}" for i, p in enumerate(parcalar, 1)
    )
    sistem = (
        "Soruyu yalnızca verilen kaynaklara dayanarak yanıtla. "
        "Yanıtı önce Türkçe, sonra İngilizce olarak ver (iki bölüm: 'Türkçe' ve 'English'). "
        "Cevap kaynaklarda yoksa 'Bu bilgi belgelerde yok. / This information is not in the "
        "documents.' de. Yanıtın sonunda kullandığın kaynak adlarını belirt.\n\n"
        "Answer only based on the given sources. "
        "Give the answer first in Turkish, then in English (two sections: 'Türkçe' and 'English'). "
        "List the source names you used at the end."
    )
    istemci = Anthropic()  # ANTHROPIC_API_KEY ortam değişkenini okur / reads the env variable
    yanit = istemci.messages.create(
        model=MODEL,
        max_tokens=800,
        system=sistem,
        messages=[{"role": "user", "content": f"{baglam}\n\nSoru / Question: {soru}"}],
    )
    return yanit.content[0].text


if __name__ == "__main__":
    ayristirici = argparse.ArgumentParser(description="Küçük RAG örneği / Small RAG example")
    ayristirici.add_argument("soru", nargs="*", help="Soru / Question")
    ayristirici.add_argument(
        "--klasor", default="belgeler", help="Belge klasörü / Documents folder (default: belgeler)"
    )
    argumanlar = ayristirici.parse_args()

    belgeler = belgeleri_oku(argumanlar.klasor)
    if not belgeler:
        sys.exit(
            f"'{argumanlar.klasor}' klasöründe .txt veya .pdf dosyası bulunamadı. / "
            f"No .txt or .pdf files found in '{argumanlar.klasor}'."
        )

    indeksle(belgeler)
    soru = " ".join(argumanlar.soru) or "Yıllık izin kaç gün?"
    print(cevapla(soru))
