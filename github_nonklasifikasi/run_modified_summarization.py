import os
import time
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_NAME = "t5-small"

input_text = """
Machine learning is a branch of artificial intelligence that allows computers to learn patterns from data.
Transformer models are one of the most important architectures in modern deep learning.
They use an attention mechanism to understand relationships between tokens in a sequence.
Transformers are widely used in natural language processing tasks such as translation, summarization,
question answering, and text generation. In this experiment, a T5 Transformer model is used to summarize
a long paragraph into a shorter version. This task is considered non-classification because the model does
not produce a class label, but generates a new text output.
"""

modified_input_text = """
In this modified experiment, the input text is changed to discuss the implementation of Transformer models
for student machine learning assignments. The assignment includes text classification, vision classification,
and a non-classification GitHub project. For the non-classification task, text summarization is selected because
it demonstrates how a Transformer can generate new text rather than only predict a category. The T5 model is used
because it treats many natural language processing problems as text-to-text tasks.
"""

def summarize_text(text, max_length=80, min_length=20, num_beams=4):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    start_time = time.time()

    input_text_with_prefix = "summarize: " + text

    inputs = tokenizer(
        input_text_with_prefix,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=max_length,
        min_length=min_length,
        num_beams=num_beams,
        early_stopping=True
    )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    end_time = time.time()
    running_time = end_time - start_time

    return summary, running_time


def main():
    print("=" * 70)
    print("GitHub Non-Klasifikasi: T5 Text Summarization")
    print("=" * 70)

    print("\nRepository GitHub yang digunakan:")
    print("https://github.com/Afrid1045/t5-text-summarization")

    print("\nJenis tugas:")
    print("Text Summarization")

    print("\nModel:")
    print("T5 Transformer / t5-small")

    print("\nKategori:")
    print("Non-klasifikasi, karena output berupa ringkasan teks, bukan label kelas.")

    print("\nMenjalankan input awal...")
    summary_1, time_1 = summarize_text(
        input_text,
        max_length=80,
        min_length=20,
        num_beams=4
    )

    print("\nMenjalankan input setelah modifikasi...")
    summary_2, time_2 = summarize_text(
        modified_input_text,
        max_length=80,
        min_length=20,
        num_beams=4
    )

    output_text = f"""
HASIL IMPLEMENTASI GITHUB NON-KLASIFIKASI

Repository GitHub:
https://github.com/Afrid1045/t5-text-summarization

Jenis Tugas:
Text Summarization

Model:
T5 Transformer / t5-small

Alasan termasuk non-klasifikasi:
Text summarization menghasilkan teks ringkasan sebagai output, bukan label kelas.

INPUT AWAL:
{input_text.strip()}

OUTPUT RINGKASAN AWAL:
{summary_1}

Waktu inference awal:
{time_1:.4f} detik

INPUT SETELAH MODIFIKASI:
{modified_input_text.strip()}

OUTPUT RINGKASAN SETELAH MODIFIKASI:
{summary_2}

Waktu inference setelah modifikasi:
{time_2:.4f} detik

Modifikasi yang dilakukan:
1. Mengganti input teks.
2. Menggunakan parameter max_length, min_length, dan num_beams untuk mengatur hasil ringkasan.
3. Menyimpan output ke file hasil_summarization.txt.

Analisis singkat:
Model T5 mampu mengubah teks panjang menjadi ringkasan yang lebih pendek. Perubahan input menghasilkan
ringkasan yang berbeda, sehingga terlihat bahwa model benar-benar memproses isi teks. Tugas ini berbeda
dari klasifikasi karena model tidak memilih kelas seperti positif/negatif atau kategori gambar, melainkan
menghasilkan urutan teks baru.
"""

    output_path = os.path.join(OUTPUT_DIR, "hasil_summarization.txt")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_text)

    print("\n" + "=" * 70)
    print("HASIL RINGKASAN AWAL")
    print("=" * 70)
    print(summary_1)

    print("\n" + "=" * 70)
    print("HASIL RINGKASAN SETELAH MODIFIKASI")
    print("=" * 70)
    print(summary_2)

    print("\nFile hasil disimpan di:")
    print(output_path)


if __name__ == "__main__":
    main()
