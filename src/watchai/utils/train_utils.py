import os
import subprocess as sp
from datetime import datetime, time, timedelta, timezone
from typing import TYPE_CHECKING

import torch
from yaml import safe_dump

if TYPE_CHECKING:
    from pydantic import BaseModel


TZ = timezone(timedelta(hours=8))

def get_timestamp():
    return datetime.now(TZ).strftime("%Y%m%d-%H%M%S")


def save_model(model, save_path):
    torch.save(model.state_dict(), save_path)
    print(f"✅ 模型已保存到: {save_path}")


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📦 可训练参数总数: {total / 1e6:.2f} M")


def print_train_info(config: "BaseModel"):
    print("⚙️  当前训练配置:")
    s = safe_dump(
        config.model_dump(mode="json"), indent=2, allow_unicode=True, sort_keys=False
    )
    print(s)


def git_sha(mark_dirty: bool = True):
    sha = (
        sp.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=sp.DEVNULL,
        )
        .decode("ascii")
        .strip()
    )
    if not mark_dirty:
        return sha

    dirty = sp.call(["git", "diff-index", "--quiet", "HEAD", "--"]) != 0
    if dirty:
        return f'{sha}-dirty'
    return sha


def make_exp_name():
    return get_timestamp() + "-" + git_sha()
