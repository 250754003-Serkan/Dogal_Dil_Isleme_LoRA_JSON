import json
import os
import time
from typing import List, Optional

import pandas as pd
import streamlit as st
import torch
from peft import PeftModel
from pydantic import BaseModel, ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "./qwen-tr-json-lora-final"

SYSTEM_PROMPT = (
    "Sen Türkçe metinlerden yapılandırılmış bilgi çıkaran bir asistansın. "
    "Sadece geçerli bir JSON nesnesi döndür. "
    "Alanlar: etkinlik, tarih (YYYY-MM-DD), saat (HH:MM), yer, katilimcilar (liste), aciklama. "
    "Metinde olmayan alanlar için null yaz."
)

class EtkinlikBilgisi(BaseModel):
    etkinlik: Optional[str] = None
    tarih: Optional[str] = None
    saat: Optional[str] = None
    yer: Optional[str] = None
    katilimcilar: Optional[List[str]] = None
    aciklama: Optional[str] = None

st.set_page_config(
    page_title="Türkçe Metinlerden JSON Bilgi Çıkarımı (LoRA)",
    page_icon="🤖",
    layout="wide",
)

@st.cache_resource
def model_ve_adaptor_yukle():
    # bnb_config = BitsAndBytesConfig(
    #     load_in_4bit=True,
    #     bnb_4bit_quant_type="nf4",
    #     bnb_4bit_compute_dtype=torch.float16,
    #     bnb_4bit_use_double_quant=True,
    # )
    # tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    if os.path.exists(ADAPTER_DIR):
        model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
        durum = "LoRA Fine-Tuned Model Yüklendi"
    else:
        model = base_model
        durum = "Temel Qwen2.5-1.5B Modeli Yüklendi (Adaptör bulunamadı)"
    model.config.use_cache = True
    return model, tokenizer, durum

def json_cikar(model, tokenizer, metin: str):
    mesajlar = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": metin},
    ]
    prompt = tokenizer.apply_chat_template(mesajlar, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    baslangic = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    sure = time.time() - baslangic
    cikti = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return cikti, sure

st.title("🤖 Türkçe Metinlerden Yapılandırılmış Bilgi Çıkarımı (JSON)")
st.caption("YZM-A609 Doğal Dil İşleme Dönem Projesi | Qwen2.5-1.5B-Instruct + QLoRA + Pydantic Şema Doğrulama")

with st.spinner("Model ve LoRA adaptörü yükleniyor..."):
    model, tokenizer, model_durumu = model_ve_adaptor_yukle()
st.sidebar.success(model_durumu)

ornekler = {
    "Örnek 1 (Akademik Duyuru)": "Duyuru: 18 Aralık 2026 günü saat 15:00'te Samsun Üniversitesi Konferans Salonu konumunda Zeynep Arslan, Emre Kaya katılımıyla dönem sonu sunumu düzenlenecektir. Not: Sunum dosyalarının toplantı öncesinde paylaşılması gerekmektedir.",
    "Örnek 2 (Çevrimiçi Toplantı)": "Bilgilendirme: 22 Aralık 2026 günü saat 10:30'da Zoom mekanında sprint planlama gerçekleşecektir.",
    "Örnek 3 (Eksik Alanlı Metin)": "Dr. Ahmet Yılmaz ile YZM-A609 proje değerlendirme toplantısı yapılacaktır.",
}

secili_ornek = st.selectbox("Hazır örnek seçin veya aşağıya kendi metninizi yazın:", list(ornekler.keys()))
girdi_metni = st.text_area("Türkçe Serbest Metin", value=ornekler[secili_ornek], height=130)

if st.button("🚀 JSON Çıkar", type="primary"):
    if not girdi_metni.strip():
        st.warning("Lütfen bir metin girin.")
    else:
        with st.spinner("JSON üretiliyor..."):
            cikti_str, sure = json_cikar(model, tokenizer, girdi_metni)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📄 Üretilen JSON Çıktısı")
            try:
                veri = json.loads(cikti_str)
                EtkinlikBilgisi(**veri)
                st.success(f"Şema Doğrulama: GEÇERLİ | Süre: {sure:.2f} sn")
                st.json(veri)
            except (json.JSONDecodeError, ValidationError, TypeError) as e:
                st.error(f"Şema Doğrulama: GEÇERSİZ ({type(e).__name__}) | Süre: {sure:.2f} sn")
                st.code(cikti_str, language="json")

        with col2:
            st.subheader("📋 Ayrıştırılmış Alanlar")
            try:
                veri = json.loads(cikti_str)
                tablo = pd.DataFrame([
                    {"Alan": k, "Değer": ", ".join(v) if isinstance(v, list) else (v if v is not None else "null")}
                    for k, v in veri.items()
                ])
                st.table(tablo)
            except Exception:
                st.info("Geçerli JSON ayrıştırılamadığı için tablo oluşturulamadı.")

if os.path.exists("karsilastirma_sonuclari.csv"):
    st.divider()
    st.subheader("📊 Deney Sonuçları Karşılaştırma Tablosu")
    df_csv = pd.read_csv("karsilastirma_sonuclari.csv")
    st.dataframe(df_csv, use_container_width=True)
