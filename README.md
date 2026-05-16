# 📈 Advanced Multivariate Time Series Forecasting: Bitcoin Price Prediction with Custom Seq2Seq LSTM

Proyek ini merupakan **Submission Akhir (Lulus dengan Predikat Bintang 5 / Advanced)** untuk kelas **[Membangun Proyek Deep Learning Tingkat Mahir](https://www.dicoding.com/)** yang diselenggarakan oleh Dicoding Indonesia bekerja sama dengan DBS Foundation dalam program **Coding Camp 2026**.

Fokus utama dari proyek ini adalah membangun model *Deep Learning* yang dikustomisasi secara mendalam (mulai dari layer, arsitektur, hingga *training loop*) untuk melakukan *forecasting* harga Bitcoin secara *multivariate* dan *multi-step* (memprediksi 24 jam ke depan sekaligus).

## 🚀 Fitur Utama & Sorotan Teknis (Key Highlights)
Berbeda dengan penggunaan *High-Level API* Keras (seperti `Sequential` atau `model.fit()`), proyek ini mendemonstrasikan kapabilitas *Low-Level* TensorFlow:
* **Model Subclassing (OOP):** Implementasi arsitektur Encoder-Decoder *Sequence-to-Sequence* (Seq2Seq) murni menggunakan `tf.keras.Model` lengkap dengan fungsi serialisasi `get_config()`.
* **Custom Layers:** Pembuatan *layer* mandiri dari nol, mencakup **Custom Multi-Head Attention**, **Custom Dense Layer**, dan **Custom Dropout**.
* **Custom Training Loop & Autograph:** Mengambil alih proses *backpropagation* secara manual menggunakan `tf.GradientTape` dan dekorator `@tf.function` untuk optimasi *Graph Mode*.
* **Teacher Forcing & Scheduled Sampling:** Implementasi teknik *Teacher Forcing* dinamis pada saat *training* untuk mempercepat konvergensi model Seq2Seq.
* **Autoregressive Inference Optimization:** Pemecahan masalah *autoregressive drift* (akumulasi *error* pada prediksi jangka panjang) dengan manajemen *state* dan fitur statis yang presisi.

## 📊 Dataset
Dataset yang digunakan adalah data historikal harga Bitcoin per jam dengan fitur-fitur teknikal multivariat.
* **Input Features:** `Close`, `Volume USDT`, `RSI`, `MACD_Hist`, `ATR`, dan fitur *engineering* tambahan `Close_Rolling_Mean_24`.
* **Window Size:** Menggunakan 72 jam data historis ke belakang.
* **Horizon:** Memprediksi 24 jam ke depan (*Multi-step forecasting*).

## 🏆 Hasil Evaluasi (Performance)
Model Seq2Seq berhasil dilatih dengan stabil dan dievaluasi menggunakan metrik **Mean Absolute Error (MAE)**. 
* **Skor MAE:** Menembus target metrik eksklusif `< 0.015` pada data uji (*test data*) dalam skala yang telah dinormalisasi.
* Model terbukti jauh mengungguli arsitektur LSTM standar (Baseline) dengan *error margin* yang sangat tipis terhadap harga aktual Bitcoin.

## 📂 Struktur Direktori
```text
📦 Advanced-TimeSeries-Bitcoin-Seq2Seq
 ┣ 📜 Nama_Submission_Akhir_DLTM.ipynb   # Source code utama proyek (Jupyter Notebook)
 ┣ 📜 model_baseline_LSTM.keras          # Saved model: Baseline LSTM
 ┣ 📜 model_seq2seq_LSTM.keras           # Saved model: Custom Seq2Seq dengan Subclassing
 ┣ 📜 requirements.txt                   # Daftar dependensi library Python
 ┗ 📜 README.md                          # Dokumentasi proyek
