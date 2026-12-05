from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "derm12345"
IMAGES_DIR = DATA_DIR / "images"
SUPPLEMENTAL_CSV = DATA_DIR / "supplements" / "derm12345_supplemental.csv"
METADATA_CSV = DATA_DIR / "metadata.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_OUTPUT_DIR = OUTPUTS_DIR / "eda"
MODELS_OUTPUT_DIR = OUTPUTS_DIR / "models"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
