import zipfile
import shutil
from pathlib import Path

def setup_environment(zip_filename):
    # 定義目錄結構
    base_dir = Path("ML_TEST")
    public_dir = base_dir / "public"
    pred_dir = base_dir / "prediction"

    # 1. 建立空資料夾
    public_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 已建立目錄: {public_dir} 與 {pred_dir}")

    # 2. 解壓縮檔案
    temp_extract_dir = base_dir / "temp_extracted"
    print(f"📦 正在解壓縮 {zip_filename}...")
    with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
        zip_ref.extractall(temp_extract_dir)

    # 3. 自動分類檔案到正確位置
    for file_path in temp_extract_dir.rglob("*"):
        if file_path.is_file():
            filename = file_path.name
            
            # testcase 與 metadata 放進 public/
            if filename.startswith("testcase") or filename.startswith("metadata"):
                shutil.move(str(file_path), str(public_dir / filename))
            # 訓練資料與 converter 放在外層 ML_TEST/
            elif filename in ["data_24_25.csv", "converter.py"]:
                shutil.move(str(file_path), str(base_dir / filename))
                
    # 清理暫存資料夾
    shutil.rmtree(temp_extract_dir)
    print("✅ 檔案分類完成！準備進入 EDA 階段。")

if __name__ == "__main__":
    # 請將這裡換成你下載的 zip 檔名
    setup_environment("download.zip")