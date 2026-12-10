"""在线模型设置的读取：环境变量、配置文件、从别的项目的 .env 按变量名读。"""

import pytest

from gameqc.config import ConfigError, base_url, load_settings, read_env_file


def test_base_url_normalized():
    assert base_url("https://relay.example.com/v1/chat/completions") == "https://relay.example.com/v1"
    assert base_url("https://relay.example.com/v1/responses/") == "https://relay.example.com/v1"
    assert base_url(" https://relay.example.com/v1 ") == "https://relay.example.com/v1"


def test_from_environment(tmp_path):
    env = {"GAMEQC_API_URL": "https://r.example.com/v1", "GAMEQC_API_KEY": "sk-a", "GAMEQC_MODEL": "gpt-x"}
    s = load_settings(tmp_path / "none.toml", env)
    assert (s.base_url, s.key, s.model, s.host) == (
        "https://r.example.com/v1",
        "sk-a",
        "gpt-x",
        "r.example.com",
    )
    assert s.source == "环境变量" and s.with_model("gpt-y").model == "gpt-y" and s.with_model(None) is s


def test_from_file_direct_and_env_override(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        '[model]\nurl = "https://r.example.com/v1/chat/completions"\nkey = "sk-a,sk-b"\nname = "m1"\n'
    )
    s = load_settings(cfg, {})
    assert (s.base_url, s.key, s.model) == ("https://r.example.com/v1", "sk-a", "m1")  # 多个密钥取第一个
    assert str(cfg) in s.source
    assert load_settings(cfg, {"GAMEQC_MODEL": "m2"}).model == "m2"  # 环境变量优先


def test_from_other_projects_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# 注释\nexport RELAY_URL=\"https://r.example.com/v1/chat/completions\"\nRELAY_KEYS='sk-1, sk-2'\n"
        "RELAY_MODEL=gpt-6-luna\nOTHER=1\n",
        encoding="utf-8",
    )
    assert read_env_file(env_file)["OTHER"] == "1"
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        f'[model]\nenv_file = "{env_file.as_posix()}"\nurl_var = "RELAY_URL"\nkey_var = "RELAY_KEYS"\n'
        'name_var = "RELAY_MODEL"\nkey = "sk-direct"\n',
        encoding="utf-8",
    )
    s = load_settings(cfg, {})
    # 直接写的 key 优先于 .env 里的，换密钥时在设置文件里写一行就行
    assert (s.base_url, s.key, s.model) == ("https://r.example.com/v1", "sk-direct", "gpt-6-luna")


def test_errors(tmp_path):
    with pytest.raises(ConfigError, match="GAMEQC_API_KEY"):
        load_settings(tmp_path / "none.toml", {"GAMEQC_API_URL": "https://r.example.com/v1"})
    bad = tmp_path / "bad.toml"
    bad.write_text("[model\n")
    with pytest.raises(ConfigError, match="格式不对"):
        load_settings(bad, {})
    windows = tmp_path / "w.toml"  # Windows 路径照抄进双引号
    windows.write_text('[model]\nenv_file = "C:\\Users\\x\\.env"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="改成 /"):
        load_settings(windows, {})
    missing_env = tmp_path / "m.toml"
    missing_env.write_text(f'[model]\nenv_file = "{(tmp_path / "nope.env").as_posix()}"\nkey_var = "K"\n')
    with pytest.raises(ConfigError, match="找不到 .env"):
        load_settings(missing_env, {})
    env_file = tmp_path / ".env"
    env_file.write_text("A=1\n")
    no_var = tmp_path / "v.toml"
    no_var.write_text(f'[model]\nenv_file = "{env_file.as_posix()}"\nkey_var = "K"\n')
    with pytest.raises(ConfigError, match="没有 K"):
        load_settings(no_var, {})
    # 默认位置由 GAMEQC_CONFIG 指定（conftest 指到了不存在的文件）
    with pytest.raises(ConfigError, match="no-such-config"):
        load_settings()
