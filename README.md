# Pipeline Deteksi Pemalsuan EVOO menggunakan SERS dan Machine Learning

**Skripsi S1 Fisika — Universitas Diponegoro, 2026**

Kode ini merupakan implementasi pipeline analisis data spektroskopi Raman
untuk mendeteksi pemalsuan *Extra Virgin Olive Oil* (EVOO) menggunakan
substrat SERS Ag/Si-wafer yang difabrikasi via *Pulsed Laser Deposition* (PLD).

---

## Isi Repositori

    evoo-sers-pipeline/
    ├── config.py                  # Parameter dan konfigurasi seluruh pipeline
    ├── requirements.txt           # Daftar library Python yang dibutuhkan
    ├── src/
    │   ├── metadata_builder.py    # Membangun tabel metadata dari folder data
    │   ├── preprocessing.py       # Preprocessing spektra SERS (5 tahap)
    │   ├── split_manager.py       # Pembagian data training dan testing
    │   ├── transforms.py          # Normalisasi spektra (SNV)
    │   ├── models.py              # Pelatihan dan evaluasi model
    │   ├── evaluation.py          # Metrik evaluasi (MCC, F1, AUC-ROC)
    │   └── interpretation.py      # Interpretasi hasil model
    └── notebooks/SKRIPSI/
        ├── 01_metadata_build.ipynb                   # Verifikasi metadata
        ├── 02_preprocessing.ipynb                    # Verifikasi preprocessing
        ├── 03_split_creation.ipynb                   # Verifikasi pembagian data
        ├── 04_task3B_karakterisasi_spektral.ipynb    # Analisis separabilitas spektral
        ├── 05_task_VCA_variance_decomposition.ipynb  # Dekomposisi variansi spektral
        └── 06_task1_deteksi_biner.ipynb              # Deteksi pemalsuan biner

---

## Cara Menjalankan

Install library yang dibutuhkan:

    pip install -r requirements.txt

Jalankan notebook secara berurutan dari 01 hingga 06
di folder notebooks/SKRIPSI/.

> **Catatan:** Data spektra SERS mentah tidak disertakan dalam repositori
> karena ukuran file yang besar. Hubungi penulis untuk akses data.

---

## Dataset

- **Sampel:** Extra Virgin Olive Oil Bertolli (EVOO)
- **Adulteran:** Corn Oil, Canola Oil, Sunflower Oil, Palm Oil, Pomace Olive Oil
- **Total spektra:** 2.460 spektra dari 145 vial
- **Rentang wavenumber:** 404-3.047 cm-1 (517 titik data per spektrum)

---

## Penulis

[Rizky Bagas Kurniawan]  
Departemen Fisika, Fakultas Sains dan Matematika, Universitas Diponegoro

Pembimbing 1: [Dr. Pandji Triadyaksa, S.Si., M.Sc., F.Med.]  
Pembimbing 2: [Dr. Affi Nur Hidayah, S.Si, M.Si.]
