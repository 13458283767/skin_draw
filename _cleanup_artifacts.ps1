<#
.SYNOPSIS
  按保留名单清理 artifacts 目录中可再生的测试与预览产物。默认只预演，不删除任何内容。

.DESCRIPTION
  删除范围（受保护名单之外）：
    - artifacts 下目录：pytest-*、*-preview
    - artifacts 下文件：preview-*.png、_*.txt
    - 项目根级：.pytest_cache 目录、startup-error.log 文件
  特殊规则：artifacts\git-repair-20261009 只删除 venv-damaged 子目录，保留
  old-repository.bundle、project-before-repair.zip、修复记录.md 三份证据。

  跳过（整体不动）：raw-20260909-220727-289445、serial-analysis-20261009、
  latency-analysis-20260927、skin-shape-review、cleanup-backup-20260926.zip、
  git-repair-20261009 自身。

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\_cleanup_artifacts.ps1
  预演：打印待删列表、可回收空间与保留清单。

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\_cleanup_artifacts.ps1 -Execute
  确认无误后实际执行删除。
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
  [switch]$Execute
)

$script:projectRoot = $PSScriptRoot
$script:rootPath = Join-Path $PSScriptRoot 'artifacts'

# 项目根级的额外清理目标，不位于 artifacts 内，原先由 _cleanup_tmp.ps1 负责
$extraTargetNames = @('.pytest_cache', 'startup-error.log')

# 整体保留，不参与任何通配匹配
$protectedDirs = @(
  'raw-20260909-220727-289445'
  'serial-analysis-20261009'
  'latency-analysis-20260927'
  'skin-shape-review'
)
$protectedFiles = @(
  'cleanup-backup-20260926.zip'
)

# git-repair 特殊处理：只裁剪 venv-damaged，保留仓库与项目备份
$gitRepairName = 'git-repair-20261009'
$gitRepairPrune = @('venv-damaged')
$gitRepairKeepFiles = @('old-repository.bundle', 'project-before-repair.zip', '修复记录.md')

# 通配删除规则
$dirPatterns = @('pytest-*', '*-preview')
$filePatterns = @('preview-*.png', '_*.txt')

function Format-Size {
  param([long]$Bytes)
  if ($Bytes -ge 1GB) { return ('{0:N2} GB' -f ($Bytes / 1GB)) }
  if ($Bytes -ge 1MB) { return ('{0:N2} MB' -f ($Bytes / 1MB)) }
  if ($Bytes -ge 1KB) { return ('{0:N1} KB' -f ($Bytes / 1KB)) }
  return ('{0} B' -f $Bytes)
}

function Get-SizeBytes {
  param([string]$Path)
  if (-not (Test-Path -LiteralPath $Path)) { return 0L }
  if (Test-Path -LiteralPath $Path -PathType Leaf) {
    return [long](Get-Item -LiteralPath $Path -Force).Length
  }
  $sum = 0L
  Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue |
    ForEach-Object { $sum += $_.Length }
  return $sum
}

function New-Entry {
  param([string]$FullPath)
  $rel = $FullPath.Substring($script:projectRoot.Length).TrimStart('\')
  $kind = '文件'
  if (Test-Path -LiteralPath $FullPath -PathType Container) { $kind = '目录' }
  [PSCustomObject]@{
    Rel   = $rel
    Path  = $FullPath
    Kind  = $kind
    Bytes = (Get-SizeBytes -Path $FullPath)
  }
}

$targets = New-Object 'System.Collections.Generic.List[object]'
$kept = New-Object 'System.Collections.Generic.List[object]'

$artifactItems = @()
if (Test-Path -LiteralPath $script:rootPath -PathType Container) {
  $artifactItems = Get-ChildItem -LiteralPath $script:rootPath -Force
}
else {
  Write-Host "未找到 artifacts 目录：$($script:rootPath)，跳过其内容。" -ForegroundColor Yellow
}

$artifactItems | Sort-Object Name | ForEach-Object {
  $name = $_.Name
  $full = $_.FullName

  # 1. 保留名单优先：命中即跳过，避免通配误删
  if ($_.PSIsContainer -and ($protectedDirs -contains $name)) {
    $kept.Add((New-Entry -FullPath $full)); return
  }
  if (-not $_.PSIsContainer -and ($protectedFiles -contains $name)) {
    $kept.Add((New-Entry -FullPath $full)); return
  }

  # 2. git-repair 只裁剪 venv-damaged
  if ($_.PSIsContainer -and $name -eq $gitRepairName) {
    $kept.Add((New-Entry -FullPath $full))
    foreach ($sub in $gitRepairPrune) {
      $subPath = Join-Path $full $sub
      if (Test-Path -LiteralPath $subPath) {
        $targets.Add((New-Entry -FullPath $subPath))
      }
      else {
        Write-Host "跳过（不存在）：$gitRepairName\$sub" -ForegroundColor DarkGray
      }
    }
    return
  }

  # 3. 通配规则
  if ($_.PSIsContainer) {
    foreach ($pattern in $dirPatterns) {
      if ($name -like $pattern) { $targets.Add((New-Entry -FullPath $full)); return }
    }
  }
  else {
    foreach ($pattern in $filePatterns) {
      if ($name -like $pattern) { $targets.Add((New-Entry -FullPath $full)); return }
    }
  }
}

# 项目根级目标：独立于 artifacts 的保护名单收集
foreach ($extraName in $extraTargetNames) {
  $extraPath = Join-Path $script:projectRoot $extraName
  if (Test-Path -LiteralPath $extraPath) {
    $targets.Add((New-Entry -FullPath $extraPath))
  }
}

# 待删清单
$totalBytes = 0L
foreach ($t in $targets) { $totalBytes += [long]$t.Bytes }

Write-Host ''
Write-Host ('待删除 {0} 项，可回收 {1}' -f $targets.Count, (Format-Size $totalBytes)) -ForegroundColor Cyan
if ($targets.Count -gt 0) {
  $targets |
    Sort-Object Kind, Rel |
    Format-Table Kind, Rel, @{ n = '大小'; e = { Format-Size $_.Bytes } } -AutoSize |
    Out-String -Width 200 |
    Write-Host
}

# 保留清单（便于核对）
if ($kept.Count -gt 0) {
  Write-Host '保留（不改动）：' -ForegroundColor DarkCyan
  $kept |
    Sort-Object Rel |
    Format-Table Rel, @{ n = '大小'; e = { Format-Size $_.Bytes } } -AutoSize |
    Out-String -Width 200 |
    Write-Host
}

# git-repair 裁剪后仍保留的内容
$gitRepairPath = Join-Path $script:rootPath $gitRepairName
if (Test-Path -LiteralPath $gitRepairPath) {
  Write-Host "裁剪后 $gitRepairName 保留内容：" -ForegroundColor DarkCyan
  foreach ($keepFile in $gitRepairKeepFiles) {
    $keepPath = Join-Path $gitRepairPath $keepFile
    if (Test-Path -LiteralPath $keepPath) {
      Write-Host ('  {0,-32} {1}' -f $keepFile, (Format-Size (Get-SizeBytes -Path $keepPath)))
    }
    else {
      Write-Host ('  {0,-32} 缺失' -f $keepFile) -ForegroundColor Yellow
    }
  }
}

if (-not $Execute) {
  Write-Host ''
  Write-Host 'DRY-RUN：未删除任何内容。' -ForegroundColor Yellow
  Write-Host '确认无误后执行：powershell -ExecutionPolicy Bypass -File .\_cleanup_artifacts.ps1 -Execute' -ForegroundColor Yellow
  return
}

# 实际删除
Write-Host ''
$freedBytes = 0L
$failed = New-Object 'System.Collections.Generic.List[object]'
foreach ($t in $targets) {
  if (-not $PSCmdlet.ShouldProcess($t.Path, '删除')) { continue }
  try {
    Remove-Item -LiteralPath $t.Path -Recurse -Force -ErrorAction Stop
    $freedBytes += [long]$t.Bytes
    Write-Host ('已删除 {0}: {1}' -f $t.Kind, $t.Rel)
  }
  catch {
    $failed.Add([PSCustomObject]@{ Rel = $t.Rel; Error = $_.Exception.Message })
  }
}

Write-Host ''
Write-Host ('实际释放 {0}，成功 {1} 项，失败 {2} 项' -f (Format-Size $freedBytes), ($targets.Count - $failed.Count), $failed.Count) -ForegroundColor Cyan
if ($failed.Count -gt 0) {
  foreach ($f in $failed) {
    Write-Host ('失败: {0} -> {1}' -f $f.Rel, $f.Error) -ForegroundColor Red
  }
  Write-Host '提示：失败项通常是文件被占用，关闭对应进程后重跑本脚本即可。' -ForegroundColor Yellow
}
