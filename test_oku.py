import os

from google import genai
from pydantic import BaseModel
from PIL import Image

class EtiketVerisi(BaseModel):
    urun_adi: str
    turkce_icindekiler: str
    enerji_kcal: float | None = None
    yag_g: float | None = None
    doymus_yag_g: float | None = None
    karbonhidrat_g: float | None = None
    seker_g: float | None = None
    lif_g: float | None = None
    protein_g: float | None = None
    tuz_g: float | None = None

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
resim = Image.open(r"C:\Users\Asus\OneDrive\Masaüstü\makine\dido.png")

yanit = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=[
        resim,
        "Bu gıda ambalajındaki yabancı dilleri yok say. Yalnızca Türkçe 'İçindekiler' metnini noktalama işaretleriyle eksiksiz çıkar ve varsa 100g besin değerleri tablosunu doldur."
    ],
    config={
        "response_mime_type": "application/json",
        "response_schema": EtiketVerisi,
    },
)

print(yanit.text)
