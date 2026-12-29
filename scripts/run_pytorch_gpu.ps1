param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Args
)

$python = "D:\Miniconda3\envs\pytorch_gpu\python.exe"

if (-not (Test-Path $python)) {
    Write-Error "Python not found: $python"
    exit 1
}

& $python @Args
