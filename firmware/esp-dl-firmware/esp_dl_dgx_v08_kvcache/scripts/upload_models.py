import os
import subprocess
import sys

Import("env")

ENC_OFFSET = "0x400000"
DEC_OFFSET = "0x700000"


def _make_flash_action(mode):
    def _flash_models(source, target, env):
        project_dir = env.subst("$PROJECT_DIR")
        enc_path = os.path.join(project_dir, "assets", f"enc_esp32s3_{mode}.espdl")
        dec_path = os.path.join(project_dir, "assets", f"dec_esp32s3_{mode}.espdl")
        for path in (enc_path, dec_path):
            if not os.path.isfile(path):
                sys.stderr.write(f"ERRO: Modelo nao encontrado: {path}\n")
                return 1

        env.AutodetectUploadPort()
        upload_port = env.subst("$UPLOAD_PORT")
        if not upload_port:
            sys.stderr.write("ERRO: Porta serial do ESP32-S3 nao detectada\n")
            return 1

        esptool_dir = env.PioPlatform().get_package_dir("tool-esptoolpy")
        esptool_py = os.path.join(esptool_dir, "esptool.py")
        python_exe = env.subst("$PYTHONEXE")
        upload_speed = env.subst("$UPLOAD_SPEED") or "921600"

        cmd = [
            python_exe,
            esptool_py,
            "--chip",
            "esp32s3",
            "--port",
            upload_port,
            "--baud",
            str(upload_speed),
            "--before",
            "default_reset",
            "--after",
            "hard_reset",
            "write_flash",
            "-z",
            "--flash_mode",
            "qio",
            "--flash_freq",
            "80m",
            "--flash_size",
            "16MB",
            ENC_OFFSET,
            enc_path,
            DEC_OFFSET,
            dec_path,
        ]
        print(f"Gravando modelos {mode} em {upload_port} ({ENC_OFFSET}, {DEC_OFFSET})...")
        result = subprocess.run(cmd, check=False)
        return result.returncode

    return _flash_models


env.AddCustomTarget(
    name="upload_models_w8a8",
    dependencies=None,
    actions=[_make_flash_action("w8a8")],
    title="Upload Models W8A8",
    description="Grava enc_esp32s3_w8a8.espdl (0x400000) e dec_esp32s3_w8a8.espdl (0x700000)",
)

env.AddCustomTarget(
    name="upload_models_w8a16",
    dependencies=None,
    actions=[_make_flash_action("w8a16")],
    title="Upload Models W8A16",
    description="Grava enc_esp32s3_w8a16.espdl (0x400000) e dec_esp32s3_w8a16.espdl (0x700000)",
)
