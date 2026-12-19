"""Küçük bir RAG örneği: Chroma + çok dilli embedding + Claude.
A small RAG example: Chroma + multilingual embeddings + Claude.

Kullanım / Usage:
    export ANTHROPIC_API_KEY="..."
    python rag_ornek.py "Yıllık izin kaç gün?"
    python rag_ornek.py "How many days of annual leave do I get?"
"""

import sys

import chromadb
from chromadb.utils import embedding_functions
from anthropic import Anthropic

MODEL = "claude-sonnet-5-5"

# Örnek belgeler (Türkçe + English). Gerçek uygulamada PDF, wiki, veritabanı vb. kaynaklardan gelir.
# Sample documents (Turkish + English). In a real app they come from PDFs, wikis, databases, etc.
BELGELER = [
    {
        "kaynak": "ik_politikasi.txt",
        "metin": (
            "Yıllık izin: Çalışanlar ilk yıl 14 gün, beş yıldan sonra 20 gün yıllık izin "
            "kullanabilir. İzin talepleri en az iki hafta önce yöneticiye bildirilir. "
            "Kullanılmayan izinlerin en fazla 5 günü ertesi yıla devredilebilir.\n"
            "Annual leave: Employees get 14 days of annual leave in the first year and 20 days "
            "after five years. Leave requests must be sent to the manager at least two weeks "
            "in advance. Up to 5 unused days can be carried over to the next year."
        ),
    },
    {
        "kaynak": "uzaktan_calisma.txt",
        "metin": (
            "Uzaktan çalışma: Çalışanlar haftada en fazla 3 gün uzaktan çalışabilir. "
            "Uzaktan çalışma günleri takım takviminde işaretlenir. Ofis günlerinde "
            "salı ve perşembe toplantıları için katılım zorunludur.\n"
            "Remote work: Employees may work remotely up to 3 days per week. Remote days are "
            "marked on the team calendar. Attendance is mandatory for the Tuesday and "
            "Thursday meetings on office days."
        ),
    },
    {
        "kaynak": "harcama_politikasi.txt",
        "metin": (
            "Harcamalar: 500 TL üzerindeki harcamalar için önceden yönetici onayı gerekir. "
            "Fişler harcamadan sonraki 30 gün içinde masraf sistemine yüklenmelidir. "
            "Seyahat harcamaları için ayrı form doldurulur.\n"
            "Expenses: Expenses above 500 TL require prior manager approval. Receipts must be "
            "uploaded to the expense system within 30 days. Travel expenses need a separate form."
        ),
    },
]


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


def indeksle() -> None:
    """Belgeleri parçalara ayırıp vektör veritabanına yazar (upsert: tekrar çalıştırmak güvenli).
    Chunks the documents and writes them to the vector DB (upsert: safe to re-run)."""
    ids, metinler, metalar = [], [], []
    for belge in BELGELER:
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
    soru = " ".join(sys.argv[1:]) or "Yıllık izin kaç gün?"
    indeksle()
    print(cevapla(soru))
