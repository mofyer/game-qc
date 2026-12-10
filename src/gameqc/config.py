"""在线模型的连接设置：接口地址、密钥、模型名。

按顺序找，先找到的为准：
1. 环境变量 GAMEQC_API_URL、GAMEQC_API_KEY、GAMEQC_MODEL；
2. 配置文件（GAMEQC_CONFIG 指定，默认 ~/.config/gameqc/config.toml）的 [model] 段。可以直接写 url / key / name，
   也可以用 env_file 指向别的项目的 .env，按 url_var / key_var / name_var 给的变量名去读，不用把密钥复制过来。
   换密钥时改那个 .env（或这里的 key）就行。

接口是 OpenAI 兼容的 Chat Completions；地址写到 /v1 为止，也接受完整的 .../chat/completions。
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_CONFIG = Path.home() / ".config" / "gameqc" / "config.toml"
_ENV_LINE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")

EXAMPLE = """[model]
# 方式一：直接写
# url = "https://中转站地址/v1"
# key = "sk-..."
# name = "gpt-6-luna"

# 方式二：从别的项目的 .env 按变量名读（多个密钥用逗号隔开时取第一个）
# env_file = "~/某项目/.env"
# url_var = "XXX_URL"
# key_var = "XXX_KEYS"
# name_var = "XXX_MODEL"
"""

# 反斜杠在双引号里是转义符，Windows 路径照抄进去会报“Invalid hex value”之类的错
PATH_HINT = "路径里有反斜杠时改成 / （C:/Users/…），或者用单引号括起来（'C:\\Users\\…'）"


class ConfigError(RuntimeError):
    """在线模型的设置缺失或写错。"""


@dataclass(frozen=True)
class ModelSettings:
    base_url: str
    key: str
    model: str
    # 设置从哪来，写进报告的说明页（不含密钥）
    source: str

    @property
    def host(self) -> str:
        return urlparse(self.base_url).hostname or self.base_url

    def with_model(self, model: str | None) -> ModelSettings:
        return self if not model else ModelSettings(self.base_url, self.key, model, self.source)


def base_url(url: str) -> str:
    """接口地址统一成 .../v1 这一级：OpenAI 的客户端自己会拼 /chat/completions。"""
    url = url.strip().rstrip("/")
    for tail in ("/chat/completions", "/responses", "/completions"):
        if url.endswith(tail):
            return url[: -len(tail)]
    return url


def read_env_file(path: Path) -> dict[str, str]:
    """读 KEY=VALUE 格式的 .env；忽略注释和空行，去掉两边的引号。"""
    if not path.exists():
        raise ConfigError(f"找不到 .env 文件：{path}")
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = _ENV_LINE.match(line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def _from_section(section: Mapping[str, object], where: Path) -> dict[str, str]:
    values = {k: str(section[k]) for k in ("url", "key", "name") if section.get(k)}
    env_file = section.get("env_file")
    if env_file:
        env_path = Path(os.path.expanduser(str(env_file)))
        env = read_env_file(env_path)
        for field in ("url", "key", "name"):
            var = section.get(f"{field}_var")
            if var and field not in values:
                if not env.get(str(var)):
                    raise ConfigError(f"{env_path} 里没有 {var}（{where} 里 {field}_var 指定的）")
                values[field] = env[str(var)]
    return values


def load_settings(path: Path | None = None, environ: Mapping[str, str] | None = None) -> ModelSettings:
    environ = os.environ if environ is None else environ
    path = path or Path(environ.get("GAMEQC_CONFIG", DEFAULT_CONFIG))
    values: dict[str, str] = {}
    source = "环境变量"
    if path.exists():
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"配置文件格式不对：{path}：{e}。{PATH_HINT}") from e
        values = _from_section(data.get("model", {}), path)
        source = f"配置文件 {path}"
    for field, var in (("url", "GAMEQC_API_URL"), ("key", "GAMEQC_API_KEY"), ("name", "GAMEQC_MODEL")):
        if environ.get(var):
            values[field] = environ[var]
    missing = [f for f in ("url", "key", "name") if not values.get(f)]
    if missing:
        raise ConfigError(
            f"在线模型的设置缺少 {'、'.join(missing)}。请设置环境变量 GAMEQC_API_URL / GAMEQC_API_KEY / "
            f"GAMEQC_MODEL，或写配置文件 {path}，格式：\n{EXAMPLE}"
        )
    key = values["key"].split(",")[0].strip()
    return ModelSettings(base_url(values["url"]), key, values["name"], source)
