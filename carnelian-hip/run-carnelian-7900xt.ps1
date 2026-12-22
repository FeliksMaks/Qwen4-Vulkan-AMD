param(
  [Parameter(Mandatory=$true)][string]$PackDir,
  [Parameter(Mandatory=$true)][string]$NativeGguf,
  [Parameter(Mandatory=$true)][string]$PleGguf,
  [Parameter(Mandatory=$true)][string]$DraftDf2p,
  [Parameter(Mandatory=$true)][string]$DraftVocab,
  [Parameter(Mandatory=$true)][string]$TokensFile,
  [string]$StrataExe = ".\strata.exe",
  [string]$HipDevice = "0",
  [int]$MaxContext = 8192,
  [int]$MaxNew = 256,
  [switch]$ChunkedGdn
)

$env:HIP_VISIBLE_DEVICES = $HipDevice
$env:STRATA_VERIFY_ASYNC_LAUNCH = "0"
if ($ChunkedGdn) { $env:STRATA_GDN_CHUNKED = "1" }

& $StrataExe `
  --pack $PackDir --native $NativeGguf --ple-gguf $PleGguf `
  --expert-profile "$PackDir\profile_all.bin" --expert-cache auto `
  --max-context $MaxContext --kv int8 --prefill 1024 `
  --tokens-file $TokensFile --max-new $MaxNew --temperature 0 `
  --spec 6 --draft-cap 6 --draft-conf 0 --suffix-draft 0 `
  --draft dflash2 --draft-model $DraftDf2p --draft-fallback none `
  --mtp-draft-vocab $DraftVocab
