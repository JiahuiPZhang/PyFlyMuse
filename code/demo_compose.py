"""Demo script: read config.json and melody.txt in the current directory and export MIDI."""

from pathlib import Path

from composer import compose_from_files


def main() -> None:
    config_path = Path("config.json")
    txt_path = Path("melody.txt")
    output_midi = Path("composed_melody.mid")

    # auto_fix=False 时遇到不自洽会输出 debug.json 并报错退出；
    # 设为 True 可在报错并生成 debug.json 后，自动以最小代价修正并保存 melody_fixed.txt
    melody = compose_from_files(
        config_path=config_path,
        txt_path=txt_path,
        auto_fix=True,
        debug_path="debug.json",
        fixed_txt_path="melody_fixed.txt",
    )
    melody.to_midi(output_midi)
    print(f"MIDI 已生成: {output_midi.resolve()} (共 {melody.bars} 小节, {melody.bpm} BPM)")


if __name__ == "__main__":
    main()