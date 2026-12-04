from google.colab import drive
from pathlib import Path
import shutil

# Mount Google Drive
drive.mount('/content/drive')
from pathlib import Path

search_root = Path("/content")

prediction_files = list(
    search_root.rglob("*predictions*.csv")
)

print("Prediction files found:", len(prediction_files))

for file_path in prediction_files:
    print(file_path)