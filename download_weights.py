"""
Скачивает веса модели с HuggingFace Hub в локальную папку model/distilbert_sarcasm/
Запуск: python download_weights.py
Требования: pip install huggingface_hub
"""
from huggingface_hub import snapshot_download
from pathlib import Path

REPO_ID = "sredZZ/sarcasm-detector-weights"
LOCAL_DIR = Path("model/distilbert_sarcasm")

def download_weights() -> None:
    if LOCAL_DIR.exists() and (LOCAL_DIR / "model.safetensors").exists():
        print(f"Веса уже загружены в {LOCAL_DIR}")
        return

    print(f"Скачиваю веса из {REPO_ID}...")
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=LOCAL_DIR,
        local_dir_use_symlinks=False,
    )
    print(f"Готово. Веса сохранены в {LOCAL_DIR}")

if __name__ == "__main__":
    download_weights()