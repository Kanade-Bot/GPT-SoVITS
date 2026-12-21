import contextlib
import os
import pickle
import shutil
import traceback
from collections import OrderedDict
from time import time as ttime

import torch
from utils import HParams

from tools.i18n.i18n import I18nAuto

i18n = I18nAuto()

# 推理入口（WebUI / API）加载的权重路径来自用户输入，所以统一走下面的 load_weights：weights_only=True
# 只还原张量与基础类型，不执行权重文件里携带的 pickle 代码。SoVITS 权重把 config 存成 utils.HParams
# 实例（纯数据容器），需要显式放行；路径固定写成权重里记录的 utils.HParams。
torch.serialization.add_safe_globals([(HParams, "utils.HParams")])


def load_weights(file, map_location="cpu", mmap=False):
    """torch.load 的安全入口，返回值与 torch.load 相同；mmap 只对磁盘上的文件有意义。"""
    try:
        return torch.load(file, map_location=map_location, weights_only=True, mmap=mmap)
    except pickle.UnpicklingError as e:
        unsafe: list[str] = []
        with contextlib.suppress(Exception):
            unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(file)
        reason = f"其中包含不受信任的对象 {', '.join(unsafe)}" if unsafe else str(e).split("\n", 1)[0]
        raise RuntimeError(
            f"无法安全加载权重 {file!r}：{reason}"
            "。权重只允许包含张量、基础类型和 utils.HParams；来源不明的权重文件不要加载。"
        ) from e


def my_save(fea, path):  #####fix issue: torch.save doesn't support chinese path
    dir = os.path.dirname(path)
    name = os.path.basename(path)
    if dir:  # 目标目录不存在时创建（权重目录已改为按需创建）
        os.makedirs(dir, exist_ok=True)
    tmp_path = f"{ttime()}.pth"
    torch.save(fea, tmp_path)
    shutil.move(tmp_path, f"{dir}/{name}")


from io import BytesIO

model_version2byte = {
    "v3": b"03",
    "v4": b"04",
    "v2Pro": b"05",
    "v2ProPlus": b"06",
    "v5dev": b"07",
    "v5turbo": b"08",
}


def my_save2(fea, path, model_version):
    dir = os.path.dirname(path)
    if dir:  # 目标目录不存在时创建（权重目录已改为按需创建）
        os.makedirs(dir, exist_ok=True)
    bio = BytesIO()
    torch.save(fea, bio)
    bio.seek(0)
    data = bio.getvalue()
    byte = model_version2byte[model_version]
    data = byte + data[2:]
    with open(path, "wb") as f:
        f.write(data)


def savee(ckpt, name, epoch, steps, hps, model_version=None, lora_rank=None):
    try:
        opt = OrderedDict()
        opt["weight"] = {}
        for key in ckpt:
            if "enc_q" in key:
                continue
            opt["weight"][key] = ckpt[key].half()
        opt["config"] = hps
        opt["info"] = f"{epoch}epoch_{steps}iteration"
        if lora_rank:
            opt["lora_rank"] = lora_rank
            my_save2(opt, f"{hps.save_weight_dir}/{name}.pth", model_version)
        elif model_version != None and "Pro" in model_version:
            my_save2(opt, f"{hps.save_weight_dir}/{name}.pth", model_version)
        else:
            my_save(opt, f"{hps.save_weight_dir}/{name}.pth")
        return "Success."
    except Exception:
        return traceback.format_exc()


"""
finetune version
00:v1
01:v2
02:v3
03:v3lora
04:v4lora
05:v2Pro
06:v2ProPlus
07:v5dev-lora
08:v5turbo-lora
"""
head2version = {
    b"00": ["v1", "v1", False],
    b"01": ["v2", "v2", False],
    b"02": ["v2", "v3", False],
    b"03": ["v2", "v3", True],
    b"04": ["v2", "v4", True],
    b"05": ["v2", "v2Pro", False],
    b"06": ["v2", "v2ProPlus", False],
    b"07": ["v2", "v5dev", True],
    b"08": ["v2", "v5turbo", True],
}
hash_pretrained_dict = {
    "dc3c97e17592963677a4a1681f30c653": ["v2", "v2", False],  # s2G488k.pth#sovits_v1_pretrained
    "43797be674a37c1c83ee81081941ed0f": ["v2", "v3", False],  # s2Gv3.pth#sovits_v3_pretrained
    "6642b37f3dbb1f76882b69937c95a5f3": ["v2", "v2", False],  # s2G2333K.pth#sovits_v2_pretrained
    "4f26b9476d0c5033e04162c486074374": ["v2", "v4", False],  # s2Gv4.pth#sovits_v4_pretrained
    "c7e9fce2223f3db685cdfa1e6368728a": [
        "v2",
        "v2Pro",
        False,
    ],  # s2Gv2Pro.pth#sovits_v2Pro_pretrained
    "66b313e39455b57ab1b0bc0b239c9d0a": [
        "v2",
        "v2ProPlus",
        False,
    ],  # s2Gv2ProPlus.pth#sovits_v2ProPlus_pretrained
    "c4ce1f839a0d271e41963f9fb16ade76": ["v2", "v5dev", False],  # s2Gv5dev.pth
    "6bc5cb2a195cc8ec22b2e723cd4d6f47": ["v2", "v5turbo", False],  # s2Gv5turbo.pth
}
import hashlib


def get_hash_from_file(sovits_path):
    with open(sovits_path, "rb") as f:
        data = f.read(8192)
    hash_md5 = hashlib.md5()
    hash_md5.update(data)
    return hash_md5.hexdigest()


def get_sovits_version_from_path_fast(sovits_path):
    ###1-if it is pretrained sovits models, by hash
    hash = get_hash_from_file(sovits_path)
    if hash in hash_pretrained_dict:
        return hash_pretrained_dict[hash]
    ###2-new weights, by head
    with open(sovits_path, "rb") as f:
        version = f.read(2)
    if version != b"PK":
        return head2version[version]
    ###3-old weights, by file size
    if_lora_v3 = False
    size = os.path.getsize(sovits_path)
    """
            v1weights:about 82942KB
                half thr:82978KB
            v2weights:about 83014KB
            v3weights:about 750MB
    """
    if size < 82978 * 1024:
        model_version = version = "v1"
    elif size < 700 * 1024 * 1024:
        model_version = version = "v2"
    else:
        version = "v2"
        model_version = "v3"
    return version, model_version, if_lora_v3


def load_sovits_new(sovits_path):
    with open(sovits_path, "rb") as f:
        meta = f.read(2)
        if meta != b"PK":
            data = b"PK" + f.read()
            bio = BytesIO()
            bio.write(data)
            bio.seek(0)
            return load_weights(bio)
    return load_weights(sovits_path)
