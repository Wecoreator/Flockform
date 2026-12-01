# Run in PyCharm's PowerShell terminal. Never overwrite existing configuration.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$destination = Join-Path $root ".env.docker"
if (Test-Path $destination) {
    throw ".env.docker already exists. Keep it; edit it manually if needed. No changes were made."
}

function New-Secret {
    $bytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    return [BitConverter]::ToString($bytes).Replace("-", "").ToLowerInvariant()
}

$contents = [IO.File]::ReadAllText((Join-Path $root ".env.docker.example"))
foreach ($key in @("POSTGRES_PASSWORD", "INGESTION_DB_PASSWORD", "WEB_DB_PASSWORD", "SYNTHESIS_DB_PASSWORD", "WEB_RATE_LIMIT_SECRET")) {
    $secret = New-Secret
    $contents = [regex]::Replace($contents, "(?m)^$key=.*$", "$key=$secret")
}
$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText($destination, $contents, $utf8)
Write-Host "Created .env.docker with separate random credentials. Existing .env and databases were not changed."
