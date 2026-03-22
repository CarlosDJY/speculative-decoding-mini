param(
    [string]$EnvName = "specdec"
)

$ErrorActionPreference = "Stop"

Write-Host "Creating conda environment '$EnvName'..."
conda create -n $EnvName python=3.11 pip -y

Write-Host "Disabling user-site package leakage for '$EnvName'..."
conda env config vars set PYTHONNOUSERSITE=1 -n $EnvName

Write-Host "Installing CUDA-enabled PyTorch..."
conda run -n $EnvName python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

Write-Host "Installing project dependencies..."
conda run -n $EnvName python -m pip install -e ".[dev]"

Write-Host "Validating isolation and torch.cuda..."
conda run -n $EnvName python -c "import site, torch; print('ENABLE_USER_SITE=', site.ENABLE_USER_SITE); print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
