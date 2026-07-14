# Project: Streaming Latent Semantic Indexing — Incremental SVD Maintenance for an Evolving Document Index

A **low-rank latent semantic representation** of a document collection that grows over time, without paying the full cost of recomputing the Singular Value Decomposition (SVD) from scratch every time new content arrives.

---

## ⚠️ Critical Requirement

This project was developed using **`uv`** (Astral's fast Python package and environment manager). **It is strictly mandatory to have `uv` installed** to manage dependencies and execute the virtual environment correctly. 

If you do not have it installed yet, you can do so by running:

```bash
# On macOS/Linux:
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh

# On Windows (PowerShell):
powershell -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"
```

---

## 🚀 Getting Started

Follow these steps after cloning the repository to get the project up and running in seconds:

### 1. Sync and install dependencies

You do not need to create a virtual environment manually. The following command will create the `.venv` environment and install all required dependencies ultra-fast:

```bash
uv sync
```

### 2. Run the project

To execute the main script:

```bash
uv run main.py
```

---

## 📌 Problem Definition

👉 **[Read the full problem definition and mathematical requirements here](./PROBLEM.md)**