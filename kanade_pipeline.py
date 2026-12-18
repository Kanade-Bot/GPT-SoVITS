r"""
kanade_v2 训练管线驱动 —— 严格复刻 webui.py 的 open1a/open1b/open1c/open1Bb/open1Ba
用法:
  .venv\Scripts\python.exe kanade_pipeline.py extract   # 1A 文本提取 + 1Ab HuBERT + 1Ac 语义
  .venv\Scripts\python.exe kanade_pipeline.py gpt       # 1Bb GPT 训练
  .venv\Scripts\python.exe kanade_pipeline.py sovits    # 1Ba SoVITS 训练
必须在 GPT-SoVITS-main 目录下运行。
"""

import json
import os
import subprocess
import sys

NOW_DIR = os.getcwd()
assert os.path.basename(NOW_DIR) == "GPT-SoVITS-main", "必须在 GPT-SoVITS-main 目录下运行"

PY = os.path.join(NOW_DIR, ".venv", "Scripts", "python.exe")  # uv sync 创建的环境
VERSION = "v2"
EXP_NAME = "kanade_v2"
EXP_ROOT = "logs"
S_DIR = os.path.join(EXP_ROOT, EXP_NAME)
INP_TEXT = os.path.abspath(r"F:\Project\gptsovits\dataset\kanade\kanade_win.list")
INP_WAV_DIR = os.path.abspath(r"F:\Project\gptsovits\dataset\kanade\audio")
IS_HALF = "True"

BERT_DIR = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
HUBERT_DIR = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
PRETRAINED_S2G = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"
PRETRAINED_S2D = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2D2333k.pth"
PRETRAINED_S1 = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"

# 训练参数（prompt.md 指定）
BATCH_SIZE = 8
GPT_EPOCHS = 10
GPT_SAVE_EVERY = 2
SOVITS_EPOCHS = 8
SOVITS_SAVE_EVERY = 2

PATHS = [
    NOW_DIR,
    os.path.join(NOW_DIR, "GPT_SoVITS", "BigVGAN"),
    os.path.join(NOW_DIR, "tools"),
    os.path.join(NOW_DIR, "tools", "asr"),
    os.path.join(NOW_DIR, "GPT_SoVITS"),
    os.path.join(NOW_DIR, "tools", "uvr5"),
]


def base_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(PATHS) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["version"] = VERSION
    env["is_half"] = IS_HALF
    env["_CUDA_VISIBLE_DEVICES"] = "0"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["no_proxy"] = "localhost, 127.0.0.1, ::1"
    env["all_proxy"] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run(script, extra_env=None, step=""):
    env = base_env()
    if extra_env:
        env.update(extra_env)
    print(f"\n===== [{step}] {PY} -s {script} =====", flush=True)
    p = subprocess.run([PY, "-s", script], cwd=NOW_DIR, env=env, check=False)
    if p.returncode != 0:
        sys.exit(f"[FAIL] {step} 退出码 {p.returncode}")
    print(f"[OK] {step}", flush=True)


def step_text():
    """1Aa 文本提取（= webui open1a）"""
    env = {
        "inp_text": INP_TEXT,
        "inp_wav_dir": INP_WAV_DIR,
        "exp_name": EXP_NAME,
        "opt_dir": S_DIR,
        "bert_pretrained_dir": BERT_DIR,
        "i_part": "0",
        "all_parts": "1",
    }
    run("GPT_SoVITS/prepare_datasets/1-get-text.py", env, "1Aa 文本提取")
    part = os.path.join(S_DIR, "2-name2text-0.txt")
    with open(part, encoding="utf8") as f:
        opt = f.read().strip("\n").split("\n")
    os.remove(part)
    with open(os.path.join(S_DIR, "2-name2text.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(opt) + "\n")
    assert len("".join(opt)) > 0, "1Aa 输出为空"
    print(f"[OK] 2-name2text.txt 行数 {len(opt)}", flush=True)


def step_hubert():
    """1Ab 语音自监督特征提取（= webui open1b, 非 Pro 不含 sv）"""
    env = {
        "inp_text": INP_TEXT,
        "inp_wav_dir": INP_WAV_DIR,
        "exp_name": EXP_NAME,
        "opt_dir": S_DIR,
        "cnhubert_base_dir": HUBERT_DIR,
        "sv_path": "GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt",
        "i_part": "0",
        "all_parts": "1",
    }
    run("GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py", env, "1Ab HuBERT特征提取")


def step_semantic():
    """1Ac 语义Token提取（= webui open1c）"""
    env = {
        "inp_text": INP_TEXT,
        "exp_name": EXP_NAME,
        "opt_dir": S_DIR,
        "pretrained_s2G": PRETRAINED_S2G,
        "s2config_path": "GPT_SoVITS/configs/s2.json",
        "i_part": "0",
        "all_parts": "1",
    }
    run("GPT_SoVITS/prepare_datasets/3-get-semantic.py", env, "1Ac 语义Token提取")
    opt = ["item_name\tsemantic_audio"]
    part = os.path.join(S_DIR, "6-name2semantic-0.tsv")
    with open(part, encoding="utf8") as f:
        opt += f.read().strip("\n").split("\n")
    os.remove(part)
    with open(os.path.join(S_DIR, "6-name2semantic.tsv"), "w", encoding="utf8") as f:
        f.write("\n".join(opt) + "\n")
    print(f"[OK] 6-name2semantic.tsv 行数 {len(opt) - 1}", flush=True)


def check_train_inputs():
    need = [
        os.path.join(S_DIR, x) for x in ("2-name2text.txt", "3-bert", "4-cnhubert", "5-wav32k", "6-name2semantic.tsv")
    ]
    missing = [x for x in need if not os.path.exists(x)]
    if missing:
        sys.exit(f"[FAIL] 缺少训练前置文件: {missing}")
    print("[OK] 训练前置文件齐全:", need, flush=True)


def step_gpt_train():
    """1Bb GPT 训练（= webui open1Bb, batch8/epoch10/每2存档）"""
    import yaml

    check_train_inputs()
    os.makedirs(os.path.join(S_DIR, "logs_s1"), exist_ok=True)
    with open("GPT_SoVITS/configs/s1longer-v2.yaml") as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    data["train"]["batch_size"] = BATCH_SIZE
    data["train"]["epochs"] = GPT_EPOCHS
    data["pretrained_s1"] = PRETRAINED_S1
    data["train"]["save_every_n_epoch"] = GPT_SAVE_EVERY
    data["train"]["if_save_every_weights"] = True
    data["train"]["if_save_latest"] = True
    data["train"]["if_dpo"] = False
    data["train"]["half_weights_save_dir"] = "GPT_weights_v2"
    data["train"]["exp_name"] = EXP_NAME
    data["train_semantic_path"] = f"{S_DIR}/6-name2semantic.tsv"
    data["train_phoneme_path"] = f"{S_DIR}/2-name2text.txt"
    data["output_dir"] = f"{S_DIR}/logs_s1_{VERSION}"
    tmp_dir = os.path.join(NOW_DIR, "TEMP")
    os.makedirs(tmp_dir, exist_ok=True)
    cfg = os.path.join(tmp_dir, "tmp_s1.yaml")
    with open(cfg, "w") as f:
        f.write(yaml.dump(data, default_flow_style=False))
    env = base_env()
    env["hz"] = "25hz"
    print(f"\n===== [1Bb GPT训练] config={cfg} =====", flush=True)
    p = subprocess.run([PY, "-s", "GPT_SoVITS/s1_train.py", "--config_file", cfg], cwd=NOW_DIR, env=env, check=False)
    if p.returncode != 0:
        sys.exit(f"[FAIL] GPT 训练退出码 {p.returncode}")
    print("[OK] GPT 训练完成", flush=True)


def step_sovits_train():
    """1Ba SoVITS 训练（= webui open1Ba, batch8/epoch8/每2存档/文本lr权重0.4）"""
    check_train_inputs()
    os.makedirs(os.path.join(S_DIR, f"logs_s2_{VERSION}"), exist_ok=True)
    with open("GPT_SoVITS/configs/s2.json") as f:
        data = json.loads(f.read())
    data["train"]["batch_size"] = BATCH_SIZE
    data["train"]["epochs"] = SOVITS_EPOCHS
    data["train"]["text_low_lr_rate"] = 0.4
    data["train"]["pretrained_s2G"] = PRETRAINED_S2G
    data["train"]["pretrained_s2D"] = PRETRAINED_S2D
    data["train"]["if_save_latest"] = True
    data["train"]["if_save_every_weights"] = True
    data["train"]["save_every_epoch"] = SOVITS_SAVE_EVERY
    data["train"]["gpu_numbers"] = "0"
    data["train"]["grad_ckpt"] = False
    data["train"]["lora_rank"] = 32
    data["model"]["version"] = VERSION
    data["data"]["exp_dir"] = S_DIR
    data["s2_ckpt_dir"] = S_DIR
    data["save_weight_dir"] = "SoVITS_weights_v2"
    data["name"] = EXP_NAME
    data["version"] = VERSION
    tmp_dir = os.path.join(NOW_DIR, "TEMP")
    os.makedirs(tmp_dir, exist_ok=True)
    cfg = os.path.join(tmp_dir, "tmp_s2.json")
    with open(cfg, "w") as f:
        f.write(json.dumps(data))
    env = base_env()
    print(f"\n===== [1Ba SoVITS训练] config={cfg} =====", flush=True)
    p = subprocess.run([PY, "-s", "GPT_SoVITS/s2_train.py", "--config", cfg], cwd=NOW_DIR, env=env, check=False)
    if p.returncode != 0:
        sys.exit(f"[FAIL] SoVITS 训练退出码 {p.returncode}")
    print("[OK] SoVITS 训练完成", flush=True)


if __name__ == "__main__":
    os.makedirs(S_DIR, exist_ok=True)
    os.makedirs("GPT_weights_v2", exist_ok=True)
    os.makedirs("SoVITS_weights_v2", exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "extract":
        step_text()
        step_hubert()
        step_semantic()
        print("=== 特征提取全部完成 ===")
    elif cmd == "gpt":
        step_gpt_train()
    elif cmd == "sovits":
        step_sovits_train()
    elif cmd == "check":
        check_train_inputs()
    else:
        sys.exit("用法: kanade_pipeline.py [extract|gpt|sovits|check]")
