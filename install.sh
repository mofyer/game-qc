#!/bin/sh
# game-qc 一行安装（macOS、Linux）：
#   curl -fsSL https://raw.githubusercontent.com/mofyer/game-qc/main/install.sh | sh
# 做的事：没有 uv 就装上 → 下载或更新 skill → 链接到 Codex 和 Claude Code 的 skills 目录 → 准备依赖和模型。
# 装到别的位置：GAMEQC_HOME=/path/to/game-qc sh install.sh；从别的仓库装：GAMEQC_REPO=<git 地址>
set -eu

REPO="https://github.com/mofyer/game-qc"
GIT_URL="${GAMEQC_REPO:-$REPO.git}"
DEST="${GAMEQC_HOME:-$HOME/.agents/skills/game-qc}"

say() { printf '%s\n' "$*"; }

# 1. uv（管理 Python 和依赖）
if ! command -v uv >/dev/null 2>&1; then
  say "==> 安装 uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  export PATH
fi

# 2. 下载或更新 skill：有 git 用 git（以后能自动更新），没有就下载压缩包
mkdir -p "$(dirname "$DEST")"
if [ -d "$DEST/.git" ]; then
  say "==> 更新 $DEST"
  git -C "$DEST" pull --ff-only
elif command -v git >/dev/null 2>&1 && git --version >/dev/null 2>&1; then
  say "==> 下载到 $DEST"
  git clone --depth 1 "$GIT_URL" "$DEST"
else
  say "==> 没有 git，下载压缩包到 $DEST"
  tmp="$(mktemp -d)"
  curl -fsSL "$REPO/archive/refs/heads/main.tar.gz" | tar -xz -C "$tmp"
  rm -rf "$DEST"
  mv "$tmp"/game-qc-main "$DEST"
  rm -rf "$tmp"
fi

# 3. 装了 Claude Code（有 ~/.claude）就链接一份过去；Codex 读 ~/.agents/skills
if [ -d "$HOME/.claude" ] && [ "$DEST" != "$HOME/.claude/skills/game-qc" ]; then
  mkdir -p "$HOME/.claude/skills"
  if [ ! -e "$HOME/.claude/skills/game-qc" ]; then
    ln -s "$DEST" "$HOME/.claude/skills/game-qc"
    say "==> 已链接到 Claude Code：~/.claude/skills/game-qc"
  fi
fi

# 4. 安装依赖、下载语音识别模型并检查环境
say "==> 准备依赖和模型（第一次要几分钟）"
uv run --project "$DEST" gameqc setup
say "==> 装好了。在 Codex 里说“用 \$game-qc 检查这段录屏”，在 Claude Code 里说“用 /game-qc 检查这段录屏”。"
