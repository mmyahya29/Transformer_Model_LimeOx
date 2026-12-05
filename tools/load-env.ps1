# Load a project KEY=value file into the current PowerShell process.
param([string]$Path = ".env")
$lineNumber = 0
foreach ($line in (Get-Content -LiteralPath $Path -ErrorAction Stop)) {
    $lineNumber++
    if ($line -match '^\s*(#|$)') { continue }
    if ($line -notmatch '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$') {
        throw "Expected NAME=value in $Path at line $lineNumber."
    }
    $name = $Matches[1]
    $value = $Matches[2].Trim()
    if ($value.Length -ge 2 -and $value[0] -in @('"', "'") -and $value[-1] -eq $value[0]) {
        $value = $value.Substring(1, $value.Length - 2)
    }
    if ($value.Length -gt 0) {
        [Environment]::SetEnvironmentVariable($name, $value, 'Process')
    }
}
