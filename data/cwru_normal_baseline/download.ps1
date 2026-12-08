$ErrorActionPreference = 'Stop'
$sourceUrl = 'https://engineering.case.edu/bearingdatacenter/normal-baseline-data'
$destination = $PSScriptRoot
$page = Invoke-WebRequest -Uri $sourceUrl
$page.Content | Set-Content -LiteralPath (Join-Path $destination 'source_page.html') -Encoding UTF8
$links = @($page.Links | Where-Object { $_.href -match '\.mat(?:\?|$)' })
if ($links.Count -eq 0) { throw 'No MATLAB download links found on the source page.' }
$manifest = @()
$failures = @()
foreach ($link in $links) {
    $url = [Uri]::new([Uri]$sourceUrl, $link.href).AbsoluteUri
    $filename = [IO.Path]::GetFileName(([Uri]$url).AbsolutePath)
    $label = [Net.WebUtility]::HtmlDecode(($link.outerHTML -replace '<[^>]+>', '')).Trim()
    $path = Join-Path $destination $filename
    $temporary = "$path.part"
    try {
        $valid = $false
        for ($attempt = 1; $attempt -le 3; $attempt++) {
            try {
                Invoke-WebRequest -Uri $url -OutFile $temporary -TimeoutSec 120
                $bytes = [IO.File]::ReadAllBytes($temporary)
                $header = [Text.Encoding]::ASCII.GetString($bytes, 0, [Math]::Min(116, $bytes.Length))
                if ($bytes.Length -lt 128 -or $header -notmatch '^MATLAB 5\.0 MAT-file') {
                    throw "Unexpected MATLAB file header for $filename"
                }
                Move-Item -LiteralPath $temporary -Destination $path -Force
                $valid = $true
                break
            } catch {
                if ($attempt -eq 3) { throw }
                Start-Sleep -Seconds (2 * $attempt)
            }
        }
        if (-not $valid) { throw "Download validation failed for $filename" }
        $fault = ''; $diameter = ''; $load = ''; $position = ''
        if ($label -match '^(IR|B|OR)(\d{3})(?:@(\d+))?_(\d+)$') {
            $fault = @{ IR = 'inner_race'; B = 'ball'; OR = 'outer_race' }[$Matches[1]]
            $diameter = ([double]$Matches[2] / 1000).ToString('0.000', [Globalization.CultureInfo]::InvariantCulture)
            $position = $Matches[3]
            $load = $Matches[4]
        }
        if ($label -match '^Normal_(\d+)$') { $fault = 'normal'; $load = $Matches[1] }
        $manifest += [PSCustomObject]@{
            filename = $filename
            dataset_label = $label
            fault_type = $fault
            fault_diameter_inches = $diameter
            motor_load_hp = $load
            outer_race_position_clock = $position
            source_url = $url
            bytes = (Get-Item -LiteralPath $path).Length
            sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
            downloaded_utc = [DateTime]::UtcNow.ToString('o')
        }
        Write-Output "[$($manifest.Count)/$($links.Count)] $filename ($label)"
    } catch {
        $failures += "$filename ($label): $($_.Exception.Message)"
        Write-Warning $failures[-1]
    }
}
$manifest | Export-Csv -LiteralPath (Join-Path $destination 'manifest.csv') -NoTypeInformation -Encoding UTF8
if ($failures.Count -gt 0) {
    $failures | Set-Content -LiteralPath (Join-Path $destination 'download_errors.txt') -Encoding UTF8
    throw "$($failures.Count) downloads failed. See download_errors.txt."
}
$totalBytes = ($manifest | Measure-Object -Property bytes -Sum).Sum
Write-Output "Complete: $($manifest.Count) MATLAB files; $totalBytes bytes; all MATLAB headers verified."

