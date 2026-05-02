# 📄 arXiv LaTeX Preprocessing Pipeline

## 📖 Overview
This project provides a robust pipeline to preprocess raw arXiv LaTeX documents into clean plain text. It is designed to handle noisy, malformed, and large-scale scientific documents efficiently for downstream NLP and LLM applications.

---

## 🚀 Features
- Convert LaTeX → plain text using `pylatexenc`
- Remove noisy LaTeX commands, figures, and metadata
- Extract meaningful content (abstract and main body)
- Filter low-quality or empty documents
- Timeout protection to prevent hangs on malformed LaTeX
- Multiprocessing support for faster execution
- Handles deep recursion in complex LaTeX structures
- Redacts sensitive information (emails, authors, etc.)

---

## ⚙️ Requirements
- Python 3.8+

Install dependencies:
```bash
pip install pylatexenc tqdm
