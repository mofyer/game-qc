# game-qc 一行安装（Windows PowerShell）：
#   irm https://raw.githubusercontent.com/mofyer/game-qc/main/install.ps1 | iex
# 做的事：没有 uv 就装上 → 下载或更新 skill → 链接到 Codex 和 Claude Code 的 skills 目录 → 准备依赖和模型。
# 装到别的位置：先设置 $env:GAMEQC_HOME = "D:\tools\game-qc"；从别的仓库装：$env:GAMEQC_REPO = "<git 地址>"
# 外部命令（uv、git）会把进度写到错误输出，所以不全局遇错即停，逐个检查退出码。
$ProgressPreference = "SilentlyContinue"

$Repo = "https://github.com/mofyer/game-qc"
$GitUrl = if ($env:GAMEQC_REPO) { $env:GAMEQC_REPO } else { "$Repo.git" }
$Dest = if ($env:GAMEQC_HOME) { $env:GAMEQC_HOME } else { Join-Path $HOME ".agents\skills\game-qc" }

function Fail($Message) {
    Write-Host "安装没完成：$Message" -ForegroundColor Red
    throw $Message
}

# 1. uv（管理 Python 和依赖）
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "==> 安装 uv"
    powershell -ExecutionPolicy ByPass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$HOME\.local\bin;$env:Path"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Fail "uv 没装上，请按 https://docs.astral.sh/uv/ 手动安装后重试" }
}

# 2. 下载或更新 skill：有 git 用 git（以后能自动更新），没有就下载压缩包
New-Item -ItemType Directory -Force -Path (Split-Path $Dest) -ErrorAction Stop | Out-Null
if (Test-Path (Join-Path $Dest ".git")) {
    Write-Host "==> 更新 $Dest"
    git -C $Dest pull --ff-only --quiet
    if ($LASTEXITCODE -ne 0) { Fail "git pull 失败" }
} elseif (Get-Command git -ErrorAction SilentlyContinue) {
    Write-Host "==> 下载到 $Dest"
    git clone --depth 1 --quiet $GitUrl $Dest
    if ($LASTEXITCODE -ne 0) { Fail "git clone 失败" }
} else {
    Write-Host "==> 没有 git，下载压缩包到 $Dest"
    $Tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("game-qc-" + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $Tmp -ErrorAction Stop | Out-Null
    $Zip = Join-Path $Tmp "main.zip"
    Invoke-WebRequest "$Repo/archive/refs/heads/main.zip" -OutFile $Zip -UseBasicParsing -ErrorAction Stop
    Expand-Archive $Zip -DestinationPath $Tmp -ErrorAction Stop
    if (Test-Path $Dest) { Remove-Item $Dest -Recurse -Force -ErrorAction Stop }
    Move-Item (Join-Path $Tmp "game-qc-main") $Dest -ErrorAction Stop
    Remove-Item $Tmp -Recurse -Force
}

# 3. 装了 Claude Code（有 ~/.claude）就用目录联接链接一份过去（不需要管理员权限）；Codex 读 ~/.agents/skills
$ClaudeSkills = Join-Path $HOME ".claude\skills"
$Link = Join-Path $ClaudeSkills "game-qc"
if ((Test-Path (Join-Path $HOME ".claude")) -and ($Dest -ne $Link) -and -not (Test-Path $Link)) {
    New-Item -ItemType Directory -Force -Path $ClaudeSkills -ErrorAction Stop | Out-Null
    New-Item -ItemType Junction -Path $Link -Target $Dest -ErrorAction Stop | Out-Null
    Write-Host "==> 已链接到 Claude Code：$Link"
}

# 4. 安装依赖、下载语音识别模型并检查环境
Write-Host "==> 准备依赖和模型（第一次要几分钟）"
uv run --project $Dest gameqc setup
if ($LASTEXITCODE -ne 0) { Fail "环境检查没通过，按上面的说明处理后重新运行安装命令" }
Write-Host '==> 装好了。在 Codex 里说“用 $game-qc 检查这段录屏”，在 Claude Code 里说“用 /game-qc 检查这段录屏”。'
