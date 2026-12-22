param(
  [Parameter(Mandatory=$true)][string]$PackDir,
  [Parameter(Mandatory=$true)][string]$NativeGguf,
  [Parameter(Mandatory=$true)][string]$PleGguf,
  [Parameter(Mandatory=$true)][string]$DraftDf2p,
  [Parameter(Mandatory=$true)][string]$DraftVocab,
  [Parameter(Mandatory=$true)][string]$TokensFile,
  [string]$StrataExe = ".\strata.exe",
  [string]$HipDevice = "1",
  [int]$MaxContext = 8192,
  [int]$MaxNew = 256
)

# Strix Halo Radeon 8060S (gfx1151, RDNA 3.5) — STRATA_HC_Q8=1 stays ON (+8.9% code / +14.2% fact)
$env:HIP_VISIBLE_DEVICES = $HipDevice
$env:STRATA_VERIFY_ASYNC_LAUNCH = "0"

& $StrataExe `
  --pack $PackDir --native $NativeGguf --ple-gguf $PleGguf `
  --expert-profile "$PackDir\profile_all.bin" --expert-cache auto `
  --max-context $MaxContext --kv int8 --prefill 512 `
  --tokens-file $TokensFile --max-new $MaxNew --temperature 0 `
  --spec 6 --draft-cap 6 --draft-conf 0 --suffix-draft 0 `
  --draft dflash2 --draft-model $DraftDf2p --draft-fallback none `
  --mtp-draft-vocab $DraftVocab
