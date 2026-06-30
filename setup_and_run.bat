@echo off
echo ============================================
echo   Brain Tumor Classifier - Setup Script
echo ============================================
echo.

echo [1/3] Creating virtual environment...
python -m venv brain_env
echo Done!

echo.
echo [2/3] Activating environment and installing packages...
call brain_env\Scripts\activate.bat
pip install -r requirements.txt
echo Done!

echo.
echo [3/3] Launching Jupyter Notebook...
echo.
echo ============================================
echo  NEXT STEPS:
echo  1. Jupyter will open in your browser
echo  2. Open brain_tumor_classification.ipynb
echo  3. Make sure your dataset folder is ready:
echo     dataset/Training/glioma
echo     dataset/Training/meningioma
echo     dataset/Training/notumor
echo     dataset/Training/pituitary
echo     dataset/Testing/... (same structure)
echo ============================================
echo.
jupyter notebook
