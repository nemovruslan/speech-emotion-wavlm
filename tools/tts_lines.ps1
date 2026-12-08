# Synthesises numbered WAV files (16 kHz mono) from a UTF-8 file of "voice|text" lines.
# Used by ser.demo_calls to build synthetic demo calls; Windows only (System.Speech).
param([string]$Lines, [string]$OutDir)
Add-Type -AssemblyName System.Speech
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$i = 0
foreach ($line in Get-Content -LiteralPath $Lines -Encoding UTF8) {
    if (-not $line.Trim()) { continue }
    $voice, $text = $line.Split('|', 2)
    $s.SelectVoice($voice)
    $s.SetOutputToWaveFile((Join-Path $OutDir ("{0:D2}.wav" -f $i)), $fmt)
    $s.Speak($text)
    $i++
}
$s.SetOutputToNull()
